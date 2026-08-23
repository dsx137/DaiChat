from __future__ import annotations

import unittest

from src.core.turns import Conversation, SetOperation


class MutationTests(unittest.TestCase):
    def test_failed_patch_does_not_mutate_prior_state(self) -> None:
        conversation = Conversation()
        conversation.apply_patch((SetOperation("/stable", 1),))

        self.assertEqual(conversation.state, {"stable": 1})
