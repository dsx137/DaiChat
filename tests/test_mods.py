from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from src.core.turns import ModReference
from src.infrastructure.mods import (
    ModAccessError,
    ModPart,
    build_backend_catalog,
    discover_frontend_mods,
    expand_frontend_mods,
)


class ModTests(unittest.TestCase):
    def test_catalog_loads_roots_and_mutates_loaded_paths_idempotently(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
- name: Root
  desc: Root description
  info: root info
  details:
    - name: Child
      desc: Child description
      info: child info
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        root = ModReference("Root")
        child = ModReference("Root", ("Child",))
        self.assertEqual(catalog.loaded_references, (root,))
        self.assertEqual(catalog.load("Root", path="0"), "Child: Child description\nchild info")
        self.assertEqual(catalog.load("Root", path="child"), "Child: Child description\nchild info")
        self.assertEqual(catalog.loaded_references, (root, child))
        self.assertEqual(catalog.loaded_mods[-1], "Child: Child description\nchild info")
        self.assertEqual(catalog.drop("Root", path="Child"), "Dropped Root:Child")
        self.assertEqual(catalog.drop("Root", path="0"), "Dropped Root:Child")
        self.assertEqual(catalog.loaded_references, (root,))

    def test_recursive_schema_is_frozen_strict_and_requires_info_or_details(self) -> None:
        model = TypeAdapter(ModPart).validate_python(
            {
                "name": "Root",
                "desc": "Root description",
                "info": "root info",
                "details": [
                    {
                        "name": "Direct",
                        "desc": "Direct description",
                        "info": "raw text",
                    },
                    {
                        "name": "Child",
                        "desc": "Child description",
                        "details": [
                            {
                                "name": "Grandchild",
                                "desc": "Grandchild description",
                                "info": "child text",
                            }
                        ],
                    },
                ],
            }
        )

        self.assertIsInstance(model, ModPart)
        assert model.details is not None
        self.assertEqual(model.details[1].name, "Child")
        with self.assertRaises(ValidationError):
            model.name = "Changed"
        with self.assertRaises(ValidationError):
            TypeAdapter(ModPart).validate_python(
                {"name": "Root", "desc": "Description", "unexpected": True, "info": "text"}
            )
        with self.assertRaises(ValidationError):
            TypeAdapter(ModPart).validate_python(
                {"name": "Root", "desc": "Description"}
            )
        for empty_part in (
            {
                "name": "",
                "desc": "description",
                "info": "text",
            },
            {
                "name": "name",
                "desc": "",
                "info": "text",
            },
            {
                "name": "name",
                "desc": "description",
                "info": "",
            },
            {
                "name": "name",
                "desc": "description",
                "details": [],
            },
            {
                "name": "name",
                "desc": "description",
                "type": "raw",
                "content": "text",
            },
        ):
            with self.subTest(empty_part=empty_part):
                with self.assertRaises(ValidationError):
                    TypeAdapter(ModPart).validate_python(empty_part)

    def test_loaded_root_includes_metadata_info_and_child_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
- name: Root
  desc: Root description
  info: direct text
  details:
    - name: Child
      desc: Child description
      info: child text
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        self.assertEqual(
            catalog.loaded_mods,
            ("Root: Root description\ndirect text\n- Child: Child description",),
        )

    def test_drill_down_accepts_case_insensitive_names_and_numeric_indexes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
- name: Root
  desc: Root description
  details:
    - name: Child
      desc: Child description
      details:
        - name: Grandchild
          desc: Grandchild description
          info: nested text
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        self.assertEqual(
            catalog.load("Root", path="child/0"),
            "Grandchild: Grandchild description\nnested text",
        )
        self.assertEqual(
            catalog.load("Root", path="0/0"),
            "Grandchild: Grandchild description\nnested text",
        )

    def test_catalog_metadata_and_access_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "raw.yaml").write_text(
                "- name: Root\n  desc: Root description\n  info: root text\n",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["raw.yaml"], {})

        self.assertEqual(catalog.entries[0].id, "Root")
        self.assertEqual(catalog.entries[0].name, "Root")
        self.assertEqual(catalog.entries[0].description, "Root description")
        self.assertEqual(catalog.loaded_mods, ("Root: Root description\nroot text",))
        with self.assertRaisesRegex(ModAccessError, "resource is not selected"):
            catalog.load("raw.yaml")
        with self.assertRaisesRegex(ModAccessError, "section was not found"):
            catalog.load("Root", path="missing")
        with self.assertRaisesRegex(ModAccessError, "unsafe path"):
            catalog.load("Root", path="../secret")
        with self.assertRaisesRegex(ModAccessError, "unsafe path"):
            catalog.load("Root", path="/secret")

    def test_invalid_backend_document_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "invalid.yaml").write_text(
                "name: Root\ndesc: Root description\ninfo: root text\n",
                encoding="utf-8",
            )

            with self.assertRaises(ValidationError):
                build_backend_catalog(directory, ["invalid.yaml"], {})

            (directory / "empty.yaml").write_text("[]\n", encoding="utf-8")
            with self.assertRaises(ValidationError):
                build_backend_catalog(directory, ["empty.yaml"], {})

    def test_frontend_files_are_text_and_preserve_mod_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "first.txt").write_text(
                "{nickname} on {date} {unknown} {mod}",
                encoding="utf-8",
            )
            (directory / "second.any").write_text("second", encoding="utf-8")

            mods = discover_frontend_mods(
                directory, {"nickname": "Tester", "date": "2026-08-25"}
            )

        self.assertEqual(mods["first.txt"].content, "Tester on 2026-08-25 {unknown} {mod}")
        self.assertEqual(
            expand_frontend_mods(mods, ["second.any", "first.txt"]),
            "second\n\nTester on 2026-08-25 {unknown} {mod}",
        )

    def test_backend_info_is_replaced_before_catalog_use(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "raw.yaml").write_text(
                "- name: '{nickname} Root'\n  desc: 'Created {date}'\n  info: '{nickname} {unknown}'\n",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(
                directory,
                ["raw.yaml"],
                {"nickname": "Tester", "date": "2026-08-25"},
            )

        self.assertEqual(
            catalog.load("Tester Root"),
            "Tester Root: Created 2026-08-25\nTester {unknown}",
        )

    def test_backend_placeholders_are_replaced_recursively_in_all_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "nested.yaml").write_text(
                """
- name: "{nickname} root"
  desc: "root {date}"
  details:
    - name: "{nickname} child"
      desc: "child {date}"
      info: "info {nickname} {date}"
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(
                directory,
                ["nested.yaml"],
                {"nickname": "Tester", "date": "2026-08-25"},
            )

        self.assertEqual(
            catalog.load("Tester root"),
            "Tester root: root 2026-08-25\n- Tester child: child 2026-08-25",
        )
        self.assertEqual(
            catalog.load("Tester root", path="Tester child"),
            "Tester child: child 2026-08-25\ninfo Tester 2026-08-25",
        )

    def test_nested_details_are_replaced_recursively(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
- name: Root
  desc: Root description
  details:
    - name: Child
      desc: Child description
      details:
        - name: Grandchild
          desc: Grandchild description
          info: "{nickname} {date} {unknown}"
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(
                directory,
                ["root.yaml"],
                {"nickname": "Tester", "date": "2026-08-25"},
            )

        self.assertEqual(
            catalog.load("Root", path="child/0"),
            "Grandchild: Grandchild description\nTester 2026-08-25 {unknown}",
        )

    def test_info_and_details_can_coexist(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
- name: Root
  desc: Root description
  info: root info
  details:
    - name: Child
      desc: Child description
      info: child info
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        self.assertEqual(
            catalog.load("Root"),
            "Root: Root description\nroot info\n- Child: Child description",
        )
        self.assertEqual(
            catalog.load("Root", path="child"),
            "Child: Child description\nchild info",
        )

    def test_backend_documents_flatten_multiple_roots_by_name(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "catalog.yaml").write_text(
                """
- name: First root
  desc: First description
  info: first info
- name: Second root
  desc: Second description
  info: second info
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["catalog.yaml"], {})

        self.assertEqual(
            tuple(entry.id for entry in catalog.entries),
            ("First root", "Second root"),
        )
        self.assertEqual(
            catalog.loaded_mods,
            (
                "First root: First description\nfirst info",
                "Second root: Second description\nsecond info",
            ),
        )

    def test_duplicate_root_names_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for filename in ("first.yaml", "second.yaml"):
                (directory / filename).write_text(
                    "- name: Shared\n  desc: Description\n  info: text\n",
                    encoding="utf-8",
                )

            with self.assertRaisesRegex(
                ValueError, "Duplicate backend mod root name: Shared"
            ):
                build_backend_catalog(
                    directory, ["first.yaml", "second.yaml"], {}
                )

    def test_legacy_type_content_shapes_are_rejected(self) -> None:
        for legacy_document in (
            {"type": "raw", "content": "text"},
            {
                "type": "progressive",
                "name": "Root",
                "desc": "Root description",
                "content": [],
            },
        ):
            with self.subTest(legacy_document=legacy_document):
                with self.assertRaises(ValidationError):
                    TypeAdapter(ModPart).validate_python(legacy_document)


if __name__ == "__main__":
    unittest.main()
