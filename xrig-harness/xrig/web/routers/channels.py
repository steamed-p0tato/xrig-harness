"""Channels page — status + WhatsApp QR pairing / logout."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

router = APIRouter()


def _whatsapp(request: Request):
    mgr = getattr(request.app.state, "channels", None)
    if mgr is None:
        return None
    for c in mgr.channels:
        if c.name == "whatsapp":
            return c
    return None


def _pair_fragment(wa) -> str:
    """The self-refreshing WhatsApp pairing card body: linked (+ logout) or QR."""
    if wa is None:
        return '<div id="wa-pair" class="muted">WhatsApp channel not enabled.</div>'

    poll = (
        'id="wa-pair" hx-get="/channels/whatsapp/qr" '
        'hx-trigger="every {s}s" hx-swap="outerHTML"'
    )
    if getattr(wa, "connected", False):
        return (
            f'<div {poll.format(s=5)}>'
            '<span class="pill on">linked</span>'
            '<form hx-post="/channels/whatsapp/logout" hx-target="#wa-pair" '
            'hx-swap="outerHTML" style="display:inline;margin-left:12px;">'
            '<button class="btn danger" type="submit">Log out</button>'
            "</form></div>"
        )
    qr = getattr(wa, "last_qr", None)
    if not qr:
        return f'<div {poll.format(s=2)}><span class="muted">waiting for QR…</span></div>'

    import segno

    # make_qr (not make) + raw bytes → exactly matches neonize's own working QR
    svg = segno.make_qr(qr).svg_inline(scale=5)
    return (
        f'<div {poll.format(s=3)}>'
        '<p class="muted" style="margin:0 0 12px;">Open WhatsApp → Linked devices → scan:</p>'
        f'<div class="qr-box">{svg}</div>'
        '<p class="muted" style="margin-top:10px;">Refreshes automatically until linked.</p>'
        "</div>"
    )


@router.get("/channels")
async def channels_page(request: Request):
    from xrig.web.app import templates

    mgr = getattr(request.app.state, "channels", None)
    names = [c.name for c in mgr.channels] if mgr else []
    wa = _whatsapp(request)
    return templates.TemplateResponse(
        request,
        "channels.html",
        {
            "title": "Channels",
            "active": names,
            "whatsapp_enabled": wa is not None,
        },
    )


@router.get("/channels/whatsapp/qr")
async def whatsapp_qr(request: Request):
    """Render the current pairing state (QR, waiting, or linked + logout)."""
    return HTMLResponse(_pair_fragment(_whatsapp(request)))


@router.post("/channels/whatsapp/logout")
async def whatsapp_logout(request: Request):
    """Unlink WhatsApp and return to the QR pairing state."""
    wa = _whatsapp(request)
    if wa is not None:
        await wa.logout()
    return HTMLResponse(_pair_fragment(wa))
