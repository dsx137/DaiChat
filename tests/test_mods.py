from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from src.core.turns import ModReference
from src.infrastructure.mods import (
    ModAccessError,
    ModCatalog,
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
        self.assertEqual(
            catalog.load("Root", path=("child",)), "Child: Child description\nchild info"
        )
        self.assertEqual(
            catalog.load("Root", path=("Child",)), "Child: Child description\nchild info"
        )
        self.assertEqual(catalog.loaded_references, (root, child))
        self.assertEqual(catalog.render(child), "Child: Child description\nchild info")
        self.assertEqual(catalog.drop("Root", path=("Child",)), "Dropped Root:Child")
        self.assertEqual(catalog.drop("Root", path=("Child",)), "Dropped Root:Child")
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

    def test_rendered_root_includes_metadata_info_and_child_summaries(self) -> None:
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
            catalog.render(ModReference("Root")),
            "Root: Root description\ndirect text\n- Child: Child description",
        )

    def test_drill_down_accepts_case_insensitive_named_segments(self) -> None:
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

        catalog.load("Root", path=("child",))
        self.assertEqual(
            catalog.load("Root", path=("child", "grandchild")),
            "Grandchild: Grandchild description\nnested text",
        )

    def test_hidden_grandchild_load_paths_are_indistinguishable_until_parent_loads(self) -> None:
        # Given
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
- name: Root
  desc: Root description
  details:
    - name: "007"
      desc: Child description
      details:
        - name: Grandchild
          desc: Grandchild description
          info: grandchild info
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        before_references = catalog.loaded_references
        before_tree = catalog.to_tree()

        failures: list[ModAccessError] = []
        for path in (("007", "probe"), ("007", "missing")):
            with self.assertRaises(ModAccessError) as raised:
                catalog.load("Root", path=path)
            failures.append(raised.exception)

        self.assertEqual(catalog.loaded_references, before_references)
        self.assertEqual(catalog.to_tree(), before_tree)
        self.assertEqual(
            [(failure.path, failure.reason) for failure in failures],
            [
                (("007", "probe"), "parent section is not loaded"),
                (("007", "missing"), "parent section is not loaded"),
            ],
        )
        for failure in failures:
            self.assertEqual(
                str(failure),
                f"Cannot access backend mod Root:{failure.path!r}: parent section is not loaded",
            )
            self.assertNotIn("Grandchild", str(failure))

        catalog.load("Root", path=("007",))
        self.assertEqual(
            catalog.load("Root", path=("007", "Grandchild")),
            "Grandchild: Grandchild description\ngrandchild info",
        )
        self.assertEqual(
            catalog.loaded_references,
            (
                ModReference("Root"),
                ModReference("Root", ("007",)),
                ModReference("Root", ("007", "Grandchild")),
            ),
        )

    def test_mod_catalog_projects_ordered_tree_and_masks_unloaded_branches(self) -> None:
        # Given
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "first.yaml").write_text(
                "- name: First root\n  desc: First description\n  info: first info\n",
                encoding="utf-8",
            )
            (directory / "second.yaml").write_text(
                """
- name: Root
  desc: Root description
  details:
    - name: First child
      desc: First child description
      details:
        - name: Hidden grandchild
          desc: Hidden grandchild description
          info: hidden grandchild info
    - name: Second child
      desc: Second child description
      info: second child info
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(
                directory, ["second.yaml", "first.yaml"], {}
            )

        # When
        tree = catalog.to_tree()

        # Then
        self.assertIsInstance(catalog, ModCatalog)
        self.assertEqual(tuple(tree[0]), ("name", "status", "desc", "info", "details"))
        self.assertEqual(
            tree,
            [
                {
                    "name": "Root",
                    "status": "loaded",
                    "desc": "Root description",
                    "info": "NONE",
                    "details": [
                        {
                            "name": "First child",
                            "status": "unloaded",
                            "desc": "First child description",
                            "info": "UNLOADED",
                            "details": "UNLOADED",
                        },
                        {
                            "name": "Second child",
                            "status": "unloaded",
                            "desc": "Second child description",
                            "info": "UNLOADED",
                            "details": "UNLOADED",
                        },
                    ],
                },
                {
                    "name": "First root",
                    "status": "loaded",
                    "desc": "First description",
                    "info": "first info",
                    "details": [],
                },
            ],
        )

    def test_mod_catalog_expands_only_loaded_child_branch(self) -> None:
        # Given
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
          info: grandchild info
    - name: Sibling
      desc: Sibling description
      info: sibling info
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        # When
        catalog.load("Root", path=("child",))

        # Then
        self.assertEqual(
            catalog.to_tree(),
            [
                {
                    "name": "Root",
                    "status": "loaded",
                    "desc": "Root description",
                    "info": "NONE",
                    "details": [
                        {
                            "name": "Child",
                            "status": "loaded",
                            "desc": "Child description",
                            "info": "NONE",
                            "details": [
                                {
                                    "name": "Grandchild",
                                    "status": "unloaded",
                                    "desc": "Grandchild description",
                                    "info": "UNLOADED",
                                    "details": "UNLOADED",
                                }
                            ],
                        },
                        {
                            "name": "Sibling",
                            "status": "unloaded",
                            "desc": "Sibling description",
                            "info": "UNLOADED",
                            "details": "UNLOADED",
                        },
                    ],
                }
            ],
        )

    def test_restore_canonicalizes_and_deduplicates_references(self) -> None:
        # Given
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
          info: grandchild info
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        # When
        catalog.restore(
            (
                ModReference("Root", ("CHILD", "grandchild")),
                ModReference("Root", ("child",)),
                ModReference("Root", ("Child", "Grandchild")),
            )
        )

        # Then
        self.assertEqual(
            catalog.loaded_references,
            (
                ModReference("Root"),
                ModReference("Root", ("Child",)),
                ModReference("Root", ("Child", "Grandchild")),
            ),
        )

    def test_restore_preserves_slash_bearing_reference_segments(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
- name: Root
  desc: Root description
  details:
    - name: A/B
      desc: Slash child description
      info: slash child info
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        catalog.load("Root", path=("A/B",))
        snapshot_references = catalog.loaded_references
        snapshot_tree = catalog.to_tree()
        self.assertEqual(
            snapshot_references,
            (ModReference("Root"), ModReference("Root", ("A/B",))),
        )

        catalog.restore(None)
        catalog.restore(snapshot_references)

        self.assertEqual(catalog.loaded_references, snapshot_references)
        self.assertEqual(catalog.to_tree(), snapshot_tree)

    def test_restore_rejects_invalid_structured_segment_without_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
- name: Root
  desc: Root description
  details:
    - name: A/B
      desc: Slash child description
      details:
        - name: Present
          desc: Present description
          info: present info
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        before_references = catalog.loaded_references
        before_tree = catalog.to_tree()

        with self.assertRaises(ModAccessError):
            catalog.restore(
                (
                    ModReference("Root", ("A/B",)),
                    ModReference("Root", ("A/B", "Missing")),
                )
            )

        self.assertEqual(catalog.loaded_references, before_references)
        self.assertEqual(catalog.to_tree(), before_tree)

    def test_restore_keeps_numeric_names_literal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
- name: Root
  desc: Root description
  details:
    - name: "007"
      desc: Literal numeric name
      info: literal info
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        self.assertEqual(
            catalog.load("Root", path=("007",)),
            "007: Literal numeric name\nliteral info",
        )
        snapshot_references = catalog.loaded_references
        snapshot_tree = catalog.to_tree()

        catalog.restore(None)
        catalog.restore(snapshot_references)

        self.assertEqual(catalog.loaded_references, snapshot_references)
        self.assertEqual(catalog.to_tree(), snapshot_tree)
        with self.assertRaisesRegex(ModAccessError, "section was not found"):
            catalog.load("Root", path=("0",))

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
        self.assertEqual(catalog.render(ModReference("Root")), "Root: Root description\nroot text")
        with self.assertRaisesRegex(ModAccessError, "resource is not selected"):
            catalog.load("raw.yaml")
        with self.assertRaisesRegex(ModAccessError, "section was not found"):
            catalog.load("Root", path=("missing",))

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
            catalog.load("Tester root", path=("Tester child",)),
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
            catalog.load("Root", path=("child",)),
            "Child: Child description\n- Grandchild: Grandchild description",
        )
        self.assertEqual(
            catalog.load("Root", path=("child", "Grandchild")),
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
            catalog.load("Root", path=("child",)),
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
            (
                catalog.render(ModReference("First root")),
                catalog.render(ModReference("Second root")),
            ),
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
