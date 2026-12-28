"""MemoryStore regression tests (connection lifecycle and literal search)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from jarvis.memory import MemoryStore


class MemoryStoreTests(unittest.TestCase):
    def test_database_file_is_not_left_locked(self) -> None:
        # On Windows an unclosed sqlite3 handle makes deleting the file fail (WinError 32).
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "jarvis.db"
            store = MemoryStore(db)
            store.add_note("hello")
            store.add_task("t")
            store.add_history("user", "hi")
            store.list_notes()
            store.stats()
            os.remove(db)  # raises PermissionError if any connection leaked
            self.assertFalse(db.exists())

    def test_search_treats_wildcards_literally(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = MemoryStore(Path(d) / "jarvis.db")
            store.add_note("100% done")
            store.add_note("plain text")
            store.add_note("snake_case name")
            self.assertEqual([n.content for n in store.search_notes("%")], ["100% done"])
            self.assertEqual([n.content for n in store.search_notes("_")], ["snake_case name"])
            self.assertEqual(len(store.search_notes("text")), 1)

    def test_rollback_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = MemoryStore(Path(d) / "jarvis.db")
            with self.assertRaises(ValueError):
                store.add_note("   ")
            self.assertEqual(store.stats()["notes"], 0)


if __name__ == "__main__":
    unittest.main()
