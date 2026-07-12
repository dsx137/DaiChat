import unittest

from src.base.api import Attachment, Bot, Message
from src.session import Session


class _FakeBot(Bot):
    def __init__(self) -> None:
        self.received_attachments = None

    def chat(self, message, system="", history=None, attachments=None, tools=None):
        self.received_attachments = list(attachments or [])
        return Message(Message.Role.ASSISTANT, "ok")


class SessionAttachmentTest(unittest.TestCase):
    def test_chat_passes_attachments_and_keeps_them_in_history(self) -> None:
        bot = _FakeBot()
        session = Session(bot=bot, nickname="test", streaming_enabled=False)
        attachment = Attachment("cat.png", "image/png", b"image-bytes")

        chunks = list(session.chat("describe", attachments=[attachment]))

        self.assertEqual(chunks, ["ok"])
        self.assertEqual(bot.received_attachments, [attachment])
        self.assertEqual(session.history[0].content, "describe")
        self.assertEqual(session.history[0].attachments, [attachment])


if __name__ == "__main__":
    unittest.main()
