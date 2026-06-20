from xrig.types import Message


def test_plain_message_serializes_string_content():
    assert Message(role="user", content="hi").to_openai() == {"role": "user", "content": "hi"}


def test_image_message_serializes_multimodal_content():
    m = Message(role="user", content="what is this?", images=["data:image/png;base64,XX"])
    d = m.to_openai()
    assert d["content"][0] == {"type": "text", "text": "what is this?"}
    assert d["content"][1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,XX"}}


def test_image_only_message_omits_text_part():
    m = Message(role="user", content="", images=["data:image/png;base64,XX"])
    parts = m.to_openai()["content"]
    assert [p["type"] for p in parts] == ["image_url"]


def test_audio_message_serializes_input_audio():
    m = Message(role="user", content="", audio=["BASE64WAV"])
    parts = m.to_openai()["content"]
    assert parts == [
        {"type": "input_audio", "input_audio": {"data": "BASE64WAV", "format": "wav"}}
    ]
