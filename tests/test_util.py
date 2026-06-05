import unittest

from src.base.api import Attachment, Message
from src.misc import util


class StripContextAttachmentTest(unittest.TestCase):
    def test_strip_context_preserves_image_only_message_without_placeholder(self) -> None:
        attachment = Attachment("cat.png", "image/png", b"image-bytes")

        messages = util.strip_context([Message(Message.Role.USER, "", [attachment])])

        self.assertEqual(messages[0].content, "")
        self.assertEqual(messages[0].attachments, [attachment])


if __name__ == "__main__":
    unittest.main()
