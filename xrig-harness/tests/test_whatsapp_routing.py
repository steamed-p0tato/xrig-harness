"""Routing/persistence logic for the WhatsApp /summon · /shoo commands.

Pure-logic tests — no neonize import (it's an optional channel dep). neonize is
only imported inside WhatsAppChannel._make_client/_run, so the channel can be
constructed and its _decide/_load_state exercised without it.
"""

from xrig.channels.whatsapp import (
    SHOO_ACK,
    SUMMON_ACK,
    WhatsAppChannel,
    _is_self_chat,
)
from xrig.config import Settings

GROUP = "123-456@g.us"
ME = "me"


def _chan(tmp_path):
    return WhatsAppChannel(Settings(home=tmp_path))


def test_self_chat_detection():
    # the real "Message Yourself" chat: from me, not a group, chat == sender == me
    assert _is_self_chat(is_group=False, is_from_me=True, chat_user=ME, sender_user=ME)
    # a 1:1 with a friend: when THEY message, chat == sender (both the friend) but
    # it's not from me → must NOT count as the self-chat (this was the bug)
    assert not _is_self_chat(
        is_group=False, is_from_me=False, chat_user="friend", sender_user="friend"
    )
    # me messaging a friend: from me, but chat (friend) != sender (me) → not self
    assert not _is_self_chat(
        is_group=False, is_from_me=True, chat_user="friend", sender_user=ME
    )
    # group → never the self-chat
    assert not _is_self_chat(
        is_group=True, is_from_me=True, chat_user=ME, sender_user=ME
    )


def test_friend_dm_ignored_until_summoned(tmp_path):
    ch = _chan(tmp_path)
    # friend's 1:1 is not self → ignored by default
    action, _ = ch._decide(chat_id="friend", is_self=False, is_from_me=False, text="hi")
    assert action == "ignore"
    # I summon it, then their messages get answered
    ch._decide(chat_id="friend", is_self=False, is_from_me=True, text="/summon")
    action, _ = ch._decide(chat_id="friend", is_self=False, is_from_me=False, text="hello?")
    assert action == "respond"


def test_self_chat_responds_by_default(tmp_path):
    ch = _chan(tmp_path)
    action, _ = ch._decide(chat_id=ME, is_self=True, is_from_me=True, text="hi")
    assert action == "respond"


def test_other_chat_ignored_by_default(tmp_path):
    ch = _chan(tmp_path)
    action, _ = ch._decide(chat_id=GROUP, is_self=False, is_from_me=False, text="hi")
    assert action == "ignore"


def test_summon_then_respond(tmp_path):
    ch = _chan(tmp_path)
    action, ack = ch._decide(chat_id=GROUP, is_self=False, is_from_me=True, text="/summon")
    assert action == "ack" and ack == SUMMON_ACK
    # subsequent messages (even from others) now get a reply
    action, _ = ch._decide(chat_id=GROUP, is_self=False, is_from_me=False, text="hello")
    assert action == "respond"


def test_shoo_then_ignore(tmp_path):
    ch = _chan(tmp_path)
    ch._decide(chat_id=GROUP, is_self=False, is_from_me=True, text="/summon")
    action, ack = ch._decide(chat_id=GROUP, is_self=False, is_from_me=True, text="/shoo")
    assert action == "ack" and ack == SHOO_ACK
    action, _ = ch._decide(chat_id=GROUP, is_self=False, is_from_me=False, text="hi again")
    assert action == "ignore"


def test_commands_from_others_are_not_honored(tmp_path):
    ch = _chan(tmp_path)
    # someone else typing /summon is just text → group stays ignored
    action, _ = ch._decide(chat_id=GROUP, is_self=False, is_from_me=False, text="/summon")
    assert action == "ignore"
    # and in the self-chat it's still a normal (responded-to) message
    action, _ = ch._decide(chat_id=ME, is_self=True, is_from_me=False, text="/summon")
    assert action == "respond"


def test_shoo_mutes_self_chat_and_summon_restores(tmp_path):
    ch = _chan(tmp_path)
    ch._decide(chat_id=ME, is_self=True, is_from_me=True, text="/shoo")
    action, _ = ch._decide(chat_id=ME, is_self=True, is_from_me=True, text="quiet?")
    assert action == "ignore"
    ch._decide(chat_id=ME, is_self=True, is_from_me=True, text="/summon")
    action, _ = ch._decide(chat_id=ME, is_self=True, is_from_me=True, text="back?")
    assert action == "respond"


def test_summon_persists_across_restart(tmp_path):
    ch = _chan(tmp_path)
    ch._decide(chat_id=GROUP, is_self=False, is_from_me=True, text="/summon")
    # a fresh channel (same home) reloads the summoned-chat state from disk
    ch2 = _chan(tmp_path)
    action, _ = ch2._decide(chat_id=GROUP, is_self=False, is_from_me=False, text="still here?")
    assert action == "respond"
