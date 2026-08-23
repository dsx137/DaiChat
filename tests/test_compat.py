from __future__ import annotations

import unittest

from src.core.turns import Conversation, MergeOperation, SetOperation


class CompatibilityTests(unittest.TestCase):
    def test_compaction_state_operations_keep_json_patch_contract(self) -> None:
        conversation = Conversation()
        conversation.apply_patch((SetOperation("/chapter", 1),))
        conversation.apply_patch((MergeOperation("", {"status": "active"}),))

        self.assertEqual(conversation.state, {"chapter": 1, "status": "active"})
