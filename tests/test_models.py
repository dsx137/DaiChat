import types
import unittest
from unittest.mock import patch

from src.base.api import Message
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
            text="hello"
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

    def test_create_bot_dispatches_gemini_channel(self) -> None:
        bot = create_bot(channel="gemini", api_key="test-key", model="gemini-pro")

        self.assertIsInstance(bot, Gemini)
        self.assertEqual(bot.model, "gemini-pro")

    def test_create_bot_dispatches_openai_channel(self) -> None:
        with patch("src.base.models.openai.OpenAI"):
            bot = create_bot(channel="openai", api_key="test-key", model="gpt-test")

        self.assertIsInstance(bot, OpenAI)
        self.assertEqual(bot.model, "gpt-test")

    def test_create_bot_rejects_unknown_channel(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported channel"):
            create_bot(channel="unknown", api_key="test-key", model="test-model")


if __name__ == "__main__":
    unittest.main()
