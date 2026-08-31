from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.core.turns import ModReference
from src.infrastructure.mods import ModAccessError, build_backend_catalog


class ModUnloadTests(unittest.TestCase):
    def test_dropping_parent_cascades_to_loaded_descendants(self) -> None:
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
- name: Other root
  desc: Other root description
  details:
    - name: Other child
      desc: Other child description
      info: other child info
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        catalog.load("Root", path=("Child",))
        catalog.load("Root", path=("Child", "Grandchild"))
        catalog.load("Root", path=("Sibling",))
        catalog.load("Other root", path=("Other child",))

        self.assertEqual(catalog.drop("Root", path=("Child",)), "Dropped Root:Child")
        self.assertEqual(
            catalog.loaded_references,
            (
                ModReference("Root"),
                ModReference("Other root"),
                ModReference("Root", ("Sibling",)),
                ModReference("Other root", ("Other child",)),
            ),
        )

    def test_dropping_hidden_grandchild_by_name_preserves_state(self) -> None:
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

        before_references = catalog.loaded_references
        before_tree = catalog.to_tree()

        with self.assertRaisesRegex(ModAccessError, "parent section is not loaded") as raised:
            catalog.drop("Root", path=("Child", "Grandchild"))

        self.assertEqual(raised.exception.path, ("Child", "Grandchild"))
        self.assertEqual(catalog.loaded_references, before_references)
        self.assertEqual(catalog.to_tree(), before_tree)

    def test_hidden_grandchild_drop_paths_are_indistinguishable_until_parent_loads(self) -> None:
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
                catalog.drop("Root", path=path)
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
            catalog.drop("Root", path=("007", "Grandchild")),
            "Dropped Root:007/Grandchild",
        )

    def test_dropping_visible_unloaded_child_is_a_noop(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                """
- name: Root
  desc: Root description
  details:
    - name: Child
      desc: Child description
      info: child info
""",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        before_references = catalog.loaded_references
        before_tree = catalog.to_tree()

        self.assertEqual(catalog.drop("Root", path=("Child",)), "Dropped Root:Child")

        self.assertEqual(catalog.loaded_references, before_references)
        self.assertEqual(catalog.to_tree(), before_tree)

    def test_dropping_root_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "root.yaml").write_text(
                "- name: Root\n  desc: Root description\n  info: root info\n",
                encoding="utf-8",
            )
            catalog = build_backend_catalog(directory, ["root.yaml"], {})

        with self.assertRaisesRegex(ModAccessError, "root cannot be dropped"):
            catalog.drop("Root")


if __name__ == "__main__":
    unittest.main()
