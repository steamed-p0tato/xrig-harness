"""WhatsApp channel — native QR-linked web bridge via neonize (whatsmeow).

Links a normal personal WhatsApp number by scanning a QR (surfaced in the web
GUI at /channels/whatsapp/qr). Runs inside the app event loop, sharing the
Runtime's agent loop + Graphiti memory. Each WhatsApp chat is its own session.

The bridge runs in a reconnect loop: whatsmeow's QR login times out after ~2 min,
so on timeout we rebuild the client and regenerate a fresh QR — otherwise the
displayed QR goes stale and the phone reports "couldn't connect". Once paired,
the session persists (sqlite) and reconnects resume without a new QR.

Note: neonize embeds a compiled whatsmeow (Go) shared lib behind a Python API.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
from pathlib import Path

from xrig.channels.base import Channel, Dispatch
from xrig.config import Settings
from xrig.media import audio_to_wav_b64

log = logging.getLogger("xrig.channels.whatsapp")

SUMMON_ACK = "🤖 Summoned — I'll reply in this chat. Send /shoo to dismiss me."
SHOO_ACK = "👋 Dismissed — I'll stop replying here. Send /summon to bring me back."


# WhatsApp nests real content inside these wrappers (a message you sent from
# another device, disappearing messages, view-once media, captioned documents).
_WRAPPERS = (
    "deviceSentMessage",
    "ephemeralMessage",
    "viewOnceMessage",
    "viewOnceMessageV2",
    "viewOnceMessageV2Extension",
    "documentWithCaptionMessage",
)


def _field(m, name):
    """A *set* sub-message field, or None. (protobuf returns an empty default —
    not None — for unset message fields, so `getattr` alone never gives None.)"""
    try:
        return getattr(m, name) if m.HasField(name) else None
    except (ValueError, AttributeError):
        return None


def _unwrap(m):
    """Drill through deviceSent/ephemeral/view-once wrappers to the real content."""
    for w in _WRAPPERS:
        inner = _field(m, w)
        if inner is not None and inner.HasField("message"):
            return _unwrap(inner.message)
    return m


def _is_self_chat(*, is_group: bool, is_from_me: bool, chat_user: str, sender_user: str) -> bool:
    """True only for the "Message Yourself" chat.

    In *any* 1:1 chat ``chat == sender`` holds for the other person's messages
    (the chat is them and the sender is them), so that alone is not enough — the
    self-chat is the one where the message is also from us and chat == sender == us.
    """
    return (
        not is_group
        and is_from_me
        and bool(chat_user)
        and chat_user == sender_user
    )


def _extract_text(m) -> str:
    """Plain text from a (already-unwrapped) message proto."""
    if m is None:
        return ""
    if getattr(m, "conversation", ""):
        return m.conversation
    ext = _field(m, "extendedTextMessage")
    if ext is not None and getattr(ext, "text", ""):
        return ext.text
    return ""


# Steers the audio model to answer a voice note conversationally. Kept terse and
# firm so it doesn't echo a transcript or hedge about "not hearing audio".
VOICE_PROMPT = (
    "[The user sent a voice message. You can hear it. Respond naturally and directly "
    "to what they said, as if you're talking with them. Do not transcribe it, do not "
    "repeat what they said, and never mention audio, voice notes, or transcription.]"
)


class WhatsAppChannel(Channel):
    name = "whatsapp"

    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = None
        self._dispatch: Dispatch | None = None
        self._task: asyncio.Task | None = None
        self._stopped = False
        self.last_qr: bytes | None = None  # raw QR payload (rendered with segno.make_qr)
        self.connected = False
        self._sent_ids: set[str] = set()  # message ids we sent → skip their echoes
        # chat_id -> explicit on/off. Default for a chat is "is it the self-chat?",
        # so the self-chat is active and every other chat is ignored until summoned.
        self._chat_enabled: dict[str, bool] = self._load_state()

    def _session_dir(self) -> Path:
        d = Path(
            self.settings.channels.whatsapp.session_dir
            or str(self.settings.home / "whatsapp")
        )
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _db_path(self) -> str:
        return str(self._session_dir() / "session.sqlite3")

    def _state_path(self) -> Path:
        return self._session_dir() / "active_chats.json"

    def _load_state(self) -> dict[str, bool]:
        p = self._state_path()
        if not p.is_file():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
        return {str(k): bool(v) for k, v in data.items()} if isinstance(data, dict) else {}

    def _save_state(self) -> None:
        try:
            self._state_path().write_text(
                json.dumps(self._chat_enabled, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            log.warning("could not persist summoned-chat state: %s", exc)

    def _remember_sent(self, resp) -> None:  # noqa: ANN001
        rid = getattr(resp, "ID", None)
        if rid:
            self._sent_ids.add(rid)
            if len(self._sent_ids) > 200:  # keep the set bounded
                self._sent_ids = set(list(self._sent_ids)[-100:])

    def _decide(
        self, *, chat_id: str, is_self: bool, is_from_me: bool, text: str
    ) -> tuple[str, str | None]:
        """Route an inbound message. Returns one of:
        ('ack', msg) — send msg, don't run the agent (a /summon|/shoo from the owner)
        ('respond', None) — run the agent on the text
        ('ignore', None) — do nothing
        """
        stripped = text.strip()
        cmd = stripped.split(None, 1)[0].lower() if stripped else ""
        if is_from_me and cmd in ("/summon", "/shoo"):
            self._chat_enabled[chat_id] = cmd == "/summon"
            self._save_state()
            return ("ack", SUMMON_ACK if cmd == "/summon" else SHOO_ACK)
        enabled = self._chat_enabled.get(chat_id, is_self)
        return ("respond", None) if enabled else ("ignore", None)

    def _make_client(self):
        from neonize.aioze.client import NewAClient
        from neonize.aioze.events import ConnectedEv, MessageEv

        client = NewAClient(self._db_path())

        @client.event(ConnectedEv)
        async def _on_connected(c, _ev):  # noqa: ANN001
            self.connected = True
            self.last_qr = None
            log.info("WhatsApp connected / paired")

        @client.event(MessageEv)
        async def _on_message(c, message):  # noqa: ANN001
            info = message.Info
            src = info.MessageSource
            # Skip the echo of replies/acks we sent (loop prevention). Our own
            # outbound messages come back as IsFromMe events; the user's manually
            # typed messages are IsFromMe too but aren't tracked here, so the
            # agent still answers them (correct for the self-chat and summoned chats).
            if info.ID in self._sent_ids:
                return
            proto = getattr(message, "Message", None)
            if proto is None:
                return
            inner = _unwrap(proto)  # drill past deviceSent/ephemeral/view-once wrappers
            text = _extract_text(inner)
            images: list[str] = []
            audio: list[str] = []

            # Vision: download an attached image and pass it to the model as a
            # base64 data URL (the caption, if any, becomes the text prompt).
            img = _field(inner, "imageMessage")
            if img is not None:
                try:
                    data = await c.download_any(inner)
                except Exception as exc:  # noqa: BLE001 — surface, don't crash the handler
                    log.warning("WhatsApp image download failed: %s", exc)
                    data = None
                if data:
                    mime = getattr(img, "mimetype", "") or "image/jpeg"
                    images.append(f"data:{mime};base64,{base64.b64encode(data).decode()}")
                    if not text:
                        text = getattr(img, "caption", "") or ""

            # Voice notes / audio: download, transcode ogg/opus → wav (off the event
            # loop), and let the audio model transcribe + answer.
            aud = _field(inner, "audioMessage")
            if aud is not None:
                try:
                    data = await c.download_any(inner)
                except Exception as exc:  # noqa: BLE001
                    log.warning("WhatsApp audio download failed: %s", exc)
                    data = None
                if data:
                    wav = await asyncio.to_thread(audio_to_wav_b64, data)
                    if wav:
                        audio.append(wav)
                        if not text:
                            text = VOICE_PROMPT

            if not text and not images and not audio:
                return
            chat_id = src.Chat.User
            if not chat_id:
                return
            is_self = _is_self_chat(
                is_group=src.IsGroup,
                is_from_me=src.IsFromMe,
                chat_user=chat_id,
                sender_user=src.Sender.User,
            )

            action, ack = self._decide(
                chat_id=chat_id,
                is_self=is_self,
                is_from_me=src.IsFromMe,
                text=text,
            )
            if action == "ignore":
                return
            if action == "ack":
                self._remember_sent(await c.send_message(src.Chat, ack))
                return
            assert self._dispatch is not None
            session = self.session_key("whatsapp", chat_id)
            reply = await self._dispatch(
                session, text, images=images or None, audio=audio or None
            )
            self._remember_sent(await c.send_message(src.Chat, reply))

        async def _qr_capture(c, qr_bytes):  # noqa: ANN001
            # store raw bytes; rendered with segno.make_qr to match neonize's
            # own (working) terminal QR exactly.
            self.last_qr = bytes(qr_bytes) if isinstance(qr_bytes, (bytes, bytearray)) else str(qr_bytes).encode()
            log.info("WhatsApp QR ready — scan it in the GUI (/channels/whatsapp/qr)")

        client.event._qr = _qr_capture  # type: ignore[attr-defined]
        return client

    async def start(self, dispatch: Dispatch) -> None:
        self._dispatch = dispatch
        self._stopped = False
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        """Keep a live QR until paired.

        neonize's ``connect()`` returns within ~1s but the whatsmeow QR login
        session keeps running in the background (Go goroutines) for ~2.5 min,
        emitting rotating QR codes. So we connect once, let that session run its
        window, and only rebuild for a *fresh* QR after it expires unpaired —
        which keeps the displayed QR valid instead of going stale.
        """
        QR_WINDOW_S = 140
        while not self._stopped:
            self._client = self._make_client()
            try:
                await self._client.connect()  # returns fast; bg session continues
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("WhatsApp bridge error: %s", exc)

            # let the QR session run; bail early if paired or stopped
            waited = 0
            while not self._stopped and not self.connected and waited < QR_WINDOW_S:
                await asyncio.sleep(3)
                waited += 3

            if self._stopped:
                break
            if self.connected:
                # paired — keep the session alive until the app stops
                while not self._stopped and self.connected:
                    await asyncio.sleep(5)
                if self._stopped:
                    break
                log.info("WhatsApp link dropped — reconnecting to resume session…")
            else:
                log.info("WhatsApp QR window expired — regenerating a fresh QR…")
                self.last_qr = None
            try:
                await self._client.disconnect()
            except Exception:
                pass
            await asyncio.sleep(1)

    async def stop(self) -> None:
        self._stopped = True
        if self._client is not None:
            try:
                await self._client.disconnect()
            except Exception:
                pass
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._client = None
        self._task = None
        self.connected = False

    def _wipe_session(self) -> None:
        """Delete the persisted pairing so reconnect needs a fresh QR."""
        base = self._db_path()
        for suffix in ("", "-shm", "-wal", "-journal"):
            with contextlib.suppress(OSError):
                Path(base + suffix).unlink()

    async def logout(self) -> None:
        """Unlink the device from WhatsApp, wipe the local session, and relaunch
        the bridge so a fresh pairing QR is generated."""
        self._stopped = True
        client = self._client
        if client is not None:
            try:
                await client.logout()  # unlink on WhatsApp's side
            except Exception as exc:
                log.warning("WhatsApp logout error: %s", exc)
                with contextlib.suppress(Exception):
                    await client.disconnect()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._client = None
        self._task = None
        self.connected = False
        self.last_qr = None
        self._sent_ids.clear()
        self._wipe_session()
        # Relaunch so the GUI shows a fresh QR for re-linking (channel stays enabled).
        if self._dispatch is not None:
            self._stopped = False
            self._task = asyncio.create_task(self._run())
