import types
import unittest
from unittest.mock import patch

import httpx
from google.genai import _api_client, errors

from src.base.api import Attachment, Message
from src.base.google_genai_compat import install_sse_comment_filter
from src.base.models import Gemini, OpenAI, create_bot, _normalize_gemini_sdk_base_url


class GeminiTest(unittest.TestCase):

    def setUp(self) -> None:
        self.client_patcher = patch("src.base.models.genai.Client")
        self.client_cls = self.client_patcher.start()
        self.client = self.client_cls.return_value
        self.addCleanup(self.client_patcher.stop)

    def test_message_to_dict_maps_roles_to_gemini_content(self) -> None:
        bot = Gemini(api_key="test-key")

        self.assertEqual(
            bot.message_to_dict(Message(Message.Role.USER, "hello")),
            {"role": "user", "parts": [{"text": "hello"}]},
        )
        self.assertEqual(
            bot.message_to_dict(Message(Message.Role.ASSISTANT, "hi")),
            {"role": "model", "parts": [{"text": "hi"}]},
        )

    def test_build_request_uses_sdk_content_and_system_instruction(self) -> None:
        bot = Gemini(api_key="test-key", max_tokens=123)
        contents, config = bot._build_request(
            message="next",
            system="system prompt",
            history=[
                Message(Message.Role.SYSTEM, "history system"),
                Message(Message.Role.USER, "before"),
                Message(Message.Role.ASSISTANT, "answer"),
            ],
        )

        self.assertEqual([content.role for content in contents], ["user", "model", "user"])
        self.assertEqual(
            [content.parts[0].text for content in contents],
            ["before", "answer", "next"],
        )
        self.assertEqual(config.max_output_tokens, 123)
        self.assertEqual(config.system_instruction, "system prompt\n\nhistory system")

    def test_build_request_includes_image_attachments(self) -> None:
        bot = Gemini(api_key="test-key")
        attachment = Attachment(
            filename="cat.png",
            mime_type="image/png",
            data=b"image-bytes",
        )

        contents, _ = bot._build_request(
            message="describe this",
            attachments=[attachment],
        )

        parts = contents[-1].parts
        self.assertEqual(parts[0].text, "describe this")
        self.assertEqual(parts[1].inline_data.mime_type, "image/png")
        self.assertEqual(parts[1].inline_data.data, b"image-bytes")

    def test_build_request_keeps_image_only_history(self) -> None:
        bot = Gemini(api_key="test-key")
        attachment = Attachment(
            filename="cat.png",
            mime_type="image/png",
            data=b"image-bytes",
        )

        contents, _ = bot._build_request(
            message="what was in the image?",
            history=[Message(Message.Role.USER, "", [attachment])],
        )

        self.assertEqual(contents[0].role, "user")
        self.assertEqual(contents[0].parts[0].inline_data.mime_type, "image/png")

    def test_init_uses_google_genai_client(self) -> None:
        Gemini(api_key="test-key", model="gemini-2.5-flash")

        self.client_cls.assert_called_once()
        self.assertEqual(self.client_cls.call_args.kwargs["api_key"], "test-key")
        self.assertIsNone(self.client_cls.call_args.kwargs["http_options"].base_url)

    def test_init_passes_custom_base_url_to_http_options(self) -> None:
        Gemini(api_key="test-key", base_url="https://example.test/v1beta")

        self.assertEqual(
            self.client_cls.call_args.kwargs["http_options"].base_url,
            "https://example.test",
        )
        self.assertEqual(
            self.client_cls.call_args.kwargs["http_options"].api_version,
            "v1beta",
        )
        self.assertEqual(
            self.client_cls.call_args.kwargs["http_options"].headers,
            {"x-goog-api-key": "test-key"},
        )

    def test_normalize_gemini_sdk_base_url_strips_sdk_appended_versions(self) -> None:
        self.assertEqual(
            _normalize_gemini_sdk_base_url("https://example.test/v1beta"),
            ("https://example.test", "v1beta"),
        )
        self.assertEqual(
            _normalize_gemini_sdk_base_url("https://example.test/v1alpha"),
            ("https://example.test", "v1alpha"),
        )
        self.assertEqual(
            _normalize_gemini_sdk_base_url("https://example.test/v1"),
            ("https://example.test", "v1"),
        )
        self.assertEqual(
            _normalize_gemini_sdk_base_url("https://example.test/custom"),
            ("https://example.test/custom", None),
        )

    def test_chat_uses_sdk_generate_content(self) -> None:
        bot = Gemini(api_key="test-key")
        self.client.models.generate_content.return_value = types.SimpleNamespace(
            candidates=[types.SimpleNamespace(
                content=types.SimpleNamespace(
                    parts=[types.SimpleNamespace(text="hello")]
                )
            )]
        )

        response = bot.chat("hi", system="system")

        self.assertEqual(response.role, Message.Role.ASSISTANT)
        self.assertEqual(response.content, "hello")
        self.client.models.generate_content.assert_called_once()
        self.assertEqual(
            self.client.models.generate_content.call_args.kwargs["model"],
            "gemini-2.5-flash",
        )

    def test_stream_uses_sdk_generate_content_stream(self) -> None:
        bot = Gemini(api_key="test-key")
        self.client.models.generate_content_stream.return_value = iter(
            [
                types.SimpleNamespace(text="a"),
                types.SimpleNamespace(text=""),
                types.SimpleNamespace(text="b"),
            ]
        )

        chunks = list(bot.stream("hi"))

        self.assertEqual(chunks, ["a", "b"])
        self.client.models.generate_content_stream.assert_called_once()

    def test_sse_comment_filter_skips_heartbeat_and_keeps_valid_json(self) -> None:
        install_sse_comment_filter()
        response = httpx.Response(
            200,
            content=b': keep-alive\n\ndata: {"text": "continued"}\n\n',
        )
        http_response = _api_client.HttpResponse(headers={}, response_stream=response)

        self.assertEqual(list(http_response.segments()), [{"text": "continued"}])

    def test_sse_comment_filter_keeps_non_comment_parse_errors(self) -> None:
        install_sse_comment_filter()
        response = httpx.Response(200, content=b"not-json\n")
        http_response = _api_client.HttpResponse(headers={}, response_stream=response)

        with self.assertRaises(errors.UnknownApiResponseError):
            list(http_response.segments())

    def test_create_bot_dispatches_gemini_channel(self) -> None:
        bot = create_bot(channel="gemini", api_key="test-key", model="gemini-pro")

        self.assertIsInstance(bot, Gemini)
        self.assertEqual(bot.model, "gemini-pro")

    def test_create_bot_dispatches_openai_channel(self) -> None:
        with patch("src.base.models.openai.OpenAI"):
            bot = create_bot(channel="openai", api_key="test-key", model="gpt-test")

        self.assertIsInstance(bot, OpenAI)
        self.assertEqual(bot.model, "gpt-test")

    def test_openai_message_to_dict_uses_multimodal_image_content(self) -> None:
        with patch("src.base.models.openai.OpenAI"):
            bot = OpenAI(api_key="test-key", model="gpt-test")

        message = Message(
            Message.Role.USER,
            "describe this",
            [Attachment("cat.png", "image/png", b"image-bytes")],
        )

        self.assertEqual(
            bot.message_to_dict(message),
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,aW1hZ2UtYnl0ZXM="
                        },
                    },
                ],
            },
        )

    def test_create_bot_rejects_unknown_channel(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported channel"):
            create_bot(channel="unknown", api_key="test-key", model="test-model")


if __name__ == "__main__":
    unittest.main()
