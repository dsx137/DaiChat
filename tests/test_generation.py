from __future__ import annotations

import unittest

from src.core.turns import Conversation


class GenerationContractTests(unittest.TestCase):
    def test_new_conversation_has_no_generated_turns(self) -> None:
        self.assertEqual(Conversation().raw_history, ())
