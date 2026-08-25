from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from src.infrastructure.mods import (
    ModAccessError,
    ModPart,
    ProgressiveModPart,
    RawModPart,
    build_backend_catalog,
    discover_frontend_mods,
)


class ModTests(unittest.TestCase):
    def test_nested_schema_is_discriminated_frozen_and_strict(self) -> None:
        model = TypeAdapter(ModPart).validate_python(
            {
                "type": "progressive",
                "name": "Root",
                "desc": "Root description",
                "content": [
                    {"type": "raw", "content": "raw text"},
                    {
                        "type": "progressive",
                        "name": "Child",
                        "desc": "Child description",
                        "content": [{"type": "raw", "content": "child text"}],
                    },
                ],
            }
        )

        self.assertIsInstance(model, ProgressiveModPart)
        self.assertIsInstance(model.content[0], RawModPart)
        with self.assertRaises(ValidationError):
            model.name = "Changed"
        with self.assertRaises(ValidationError):
            TypeAdapter(ModPart).validate_python(
                {"type": "raw", "content": "text", "unexpected": True}
            )
        with self.assertRaises(ValidationError):
            TypeAdapter(ModPart).validate_python(
                {"type": "unknown", "content": "text"}
            )
        for empty_part in (
            {"type": "raw", "content": ""},
            {
                "type": "progressive",
                "name": "",
                "desc": "description",
                "content": [],
            },
            {
                "type": "progressive",
                "name": "name",
                "desc": "",
                "content": [],
            },
        ):
            with self.subTest(empty_part=empty_part):
                with self.assertRaises(ValidationError):
                    TypeAdapter(ModPart).validate_python(empty_part)

    def test_shallow_read_includes_metadata_direct_raw_and_child_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
type: progressive
name: Root
desc: Root description
content:
  - type: raw
    content: direct text
  - type: progressive
    name: Child
    desc: Child description
    content:
      - type: raw
        content: child text
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        self.assertEqual(catalog.read("root.yaml"), "Root: Root description\ndirect text\n- Child: Child description")

    def test_drill_down_accepts_case_insensitive_names_and_numeric_indexes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
type: progressive
name: Root
desc: Root description
content:
  - type: progressive
    name: Child
    desc: Child description
    content:
      - type: raw
        content: nested text
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        self.assertEqual(catalog.read("root.yaml", path="child/0"), "nested text")
        self.assertEqual(catalog.read("root.yaml", path="0/0"), "nested text")

    def test_raw_root_and_access_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "raw.yaml").write_text(
                "type: raw\ncontent: root text\n",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["raw.yaml"], {})

        self.assertEqual(catalog.read("raw.yaml"), "root text")
        with self.assertRaisesRegex(ModAccessError, "resource is not selected"):
            catalog.read("missing.yaml")
        with self.assertRaisesRegex(ModAccessError, "section was not found"):
            catalog.read("raw.yaml", path="missing")
        with self.assertRaisesRegex(ModAccessError, "unsafe path"):
            catalog.read("raw.yaml", path="../secret")
        with self.assertRaisesRegex(ModAccessError, "unsafe path"):
            catalog.read("raw.yaml", path="/secret")

    def test_invalid_backend_document_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "invalid.yaml").write_text(
                "type: progressive\nname: Root\ncontent: []\n",
                encoding="utf-8",
            )

            with self.assertRaises(ValidationError):
                build_backend_catalog(directory, ["invalid.yaml"], {})

    def test_frontend_content_is_replaced_at_discovery_and_unknown_values_remain(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "frontend.yaml").write_text(
                "name: Frontend\ncontent: '{nickname} on {date} {unknown}'\n",
                encoding="utf-8",
            )

            mods = discover_frontend_mods(
                directory, {"nickname": "Tester", "date": "2026-08-25"}
            )

        self.assertEqual(mods["frontend.yaml"].content, "Tester on 2026-08-25 {unknown}")

    def test_backend_raw_content_is_replaced_before_catalog_use(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "raw.yaml").write_text(
                "type: raw\ncontent: '{nickname} {unknown}'\n",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(
                directory, ["raw.yaml"], {"nickname": "Tester"}
            )

        self.assertEqual(catalog.read("raw.yaml"), "Tester {unknown}")

    def test_nested_progressive_content_is_replaced_recursively(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
type: progressive
name: Root
desc: Root description
content:
  - type: progressive
    name: Child
    desc: Child description
    content:
      - type: raw
        content: "{nickname} {date} {unknown}"
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(
                directory,
                ["root.yaml"],
                {"nickname": "Tester", "date": "2026-08-25"},
            )

        self.assertEqual(
            catalog.read("root.yaml", path="child/0"),
            "Tester 2026-08-25 {unknown}",
        )


if __name__ == "__main__":
    unittest.main()
