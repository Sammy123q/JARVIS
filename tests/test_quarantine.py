"""Quarantine fidelity, final-removal ordering, and Session 2 command-routing tests.

All tests here are real automated tests against temporary SQLite databases and temporary
backup directories. No network, no API keys, and no real user data are involved.
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from jarvis import brain
from jarvis.ai import JarvisAssistant
from jarvis.config import JarvisConfig

SECRET_Q = "Mail me at alice.private@example.com about the plan"
SECRET_A = "Sure, I will write to alice.private@example.com"


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.db = root / "data" / "jarvis_memory.db"
        self.backup = root / "backup"
        self.backup.mkdir()
        (self.backup / "deleted_30_days").mkdir()

    def _insert_raw_row(self, question: str, answer: str, mem_type: str = "temporary") -> int:
        # Insert directly (bypassing save_exchange) so the active row holds unredacted text.
        with brain._connect_memory(self.db) as conn:
            cur = conn.execute(
                "INSERT INTO memory (time, question, answer, memory_type) VALUES (?, ?, ?, ?)",
                ("2026-01-01 00:00:00 UTC", question, answer, mem_type),
            )
            return int(cur.lastrowid)

    def _quarantine(self, row_id: int, when: datetime | None = None) -> dict:
        with brain._connect_memory(self.db) as conn:
            row = conn.execute(
                "SELECT id, time, question, answer, memory_type FROM memory WHERE id = ?",
                (row_id,),
            ).fetchone()
            return brain._quarantine_and_delete_row(
                conn,
                tuple(row),
                reason="test",
                confirmation_status="confirmed",
                backup_root=self.backup,
                now_utc=when,
            )

    def _q_status(self, qid: str) -> str:
        with closing(sqlite3.connect(self.db)) as conn:
            return conn.execute(
                "SELECT status FROM memory_quarantine WHERE quarantine_id = ?", (qid,)
            ).fetchone()[0]


class QuarantineFidelityTests(_Base):
    def test_restore_is_exact_while_archive_and_logs_are_redacted(self) -> None:
        self.assertNotEqual(brain.redact(SECRET_Q), SECRET_Q, "fixture must be redactable")
        row_id = self._insert_raw_row(SECRET_Q, SECRET_A)
        info = self._quarantine(row_id)
        qid = info["quarantine_id"]

        # SQLite quarantine row keeps the exact originals.
        with closing(sqlite3.connect(self.db)) as conn:
            q, a = conn.execute(
                "SELECT question, answer FROM memory_quarantine WHERE quarantine_id = ?", (qid,)
            ).fetchone()
        self.assertEqual((q, a), (SECRET_Q, SECRET_A))

        # On-disk archive contains only redacted text.
        archive_text = "".join(
            p.read_text(encoding="utf-8") for p in (self.backup / "deleted_30_days").iterdir()
        )
        self.assertNotIn("alice.private@example.com", archive_text)
        self.assertIn("REDACTED", archive_text)

        # Audit log contains no private text.
        with closing(sqlite3.connect(self.db)) as conn:
            audit = " ".join(str(r) for r in conn.execute("SELECT * FROM deletion_audit"))
        self.assertNotIn("alice.private@example.com", audit)

        # Restore reproduces the original row byte-for-byte.
        res = brain.restore_quarantined_item(
            qid, db_path=self.db, backup_dir=self.backup, timeout_seconds=None, announce=False
        )
        self.assertTrue(res["ok"], res)
        with closing(sqlite3.connect(self.db)) as conn:
            restored = conn.execute(
                "SELECT question, answer, memory_type FROM memory WHERE id = ?", (row_id,)
            ).fetchone()
            audit = " ".join(str(r) for r in conn.execute("SELECT * FROM deletion_audit"))
        self.assertEqual(restored, (SECRET_Q, SECRET_A, "temporary"))
        self.assertNotIn("alice.private@example.com", audit)

    def test_restore_listing_preview_is_redacted(self) -> None:
        self._quarantine(self._insert_raw_row(SECRET_Q, SECRET_A))
        items = brain.list_quarantined_items(db_path=self.db)
        self.assertNotIn("alice.private@example.com", items[0]["preview"])


class FinalRemovalOrderingTests(_Base):
    def _old_quarantine(self) -> str:
        when = datetime.now(timezone.utc) - timedelta(days=brain.QUARANTINE_RETENTION_DAYS + 2)
        return self._quarantine(self._insert_raw_row(SECRET_Q, SECRET_A), when)["quarantine_id"]

    def _purge(self, qid: str) -> dict:
        return brain.cleanup_purge_quarantined(
            qid,
            db_path=self.db,
            backup_dir=self.backup,
            input_fn=lambda _p: "yes",
            timeout_seconds=None,
            announce=False,
        )

    def test_unlink_failure_does_not_mark_final_removed(self) -> None:
        qid = self._old_quarantine()
        with mock.patch.object(Path, "unlink", side_effect=PermissionError("locked")):
            res = self._purge(qid)
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "archive_removal_failed")
        self.assertIn("FAILED", res["message"])
        self.assertEqual(self._q_status(qid), "quarantined")
        with closing(sqlite3.connect(self.db)) as conn:
            actions = [r[0] for r in conn.execute(
                "SELECT confirmation_status FROM deletion_audit WHERE action = 'FINAL_REMOVAL'")]
        self.assertIn("archive_removal_failed", actions)

        # Item is still restorable, and a later retry succeeds.
        self.assertTrue(any(i["quarantine_id"] == qid for i in brain.list_quarantined_items(db_path=self.db)))
        res2 = self._purge(qid)
        self.assertTrue(res2["ok"], res2)
        self.assertEqual(self._q_status(qid), "final_removed")
        self.assertEqual(list((self.backup / "deleted_30_days").iterdir()), [])

    def test_success_removes_archive_then_marks_and_scrubs_original_text(self) -> None:
        qid = self._old_quarantine()
        res = self._purge(qid)
        self.assertTrue(res["ok"], res)
        self.assertEqual(self._q_status(qid), "final_removed")
        with closing(sqlite3.connect(self.db)) as conn:
            q, a = conn.execute(
                "SELECT question, answer FROM memory_quarantine WHERE quarantine_id = ?", (qid,)
            ).fetchone()
        self.assertNotIn("alice.private@example.com", q + a)


class CommandRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        d = Path(self._tmp.name)
        cfg = JarvisConfig(data_dir=d, workspace_dir=d, offline_only=True)
        self.assistant = JarvisAssistant(cfg)
        self.db = self.assistant.gemini.brain_db_path

    def _types(self) -> dict[int, str]:
        with brain._connect_memory(self.db) as conn:
            return {r[0]: r[1] for r in conn.execute("SELECT id, memory_type FROM memory")}

    def test_keep_and_unkeep_route_with_expected_arguments(self) -> None:
        with mock.patch("jarvis.ai.brain_classify_exchange", return_value="ok") as m:
            r1 = self.assistant.ask("keep 3", announce=False)
            r2 = self.assistant.ask("unkeep #4", announce=False)
            r3 = self.assistant.ask("keep", announce=False)
        self.assertEqual(m.call_args_list[0].args, ("3", "permanent"))
        self.assertEqual(m.call_args_list[1].args, ("#4", "temporary"))
        self.assertEqual(m.call_args_list[2].args, ("", "permanent"))
        self.assertEqual((r1.model, r2.model, r3.model), ("keep", "unkeep", "keep"))

    def test_keep_and_unkeep_change_real_rows_and_reject_invalid_ids(self) -> None:
        rid = brain.save_exchange("q", "a", memory_type="temporary", db_path=self.db)
        # Real classification flow with an injected confirmation (same function ai.py routes to).
        brain.classify_exchange(
            str(rid), "permanent", db_path=self.db,
            input_fn=lambda _p: "yes", timeout_seconds=None, announce=False,
        )
        self.assertEqual(self._types()[rid], "permanent")
        brain.classify_exchange(
            str(rid), "temporary", db_path=self.db,
            input_fn=lambda _p: "yes", timeout_seconds=None, announce=False,
        )
        self.assertEqual(self._types()[rid], "temporary")
        # Declined confirmation and invalid ids are no-ops.
        brain.classify_exchange(
            str(rid), "permanent", db_path=self.db,
            input_fn=lambda _p: "no", timeout_seconds=None, announce=False,
        )
        before = self._types()
        self.assistant.ask("keep not-a-number", announce=False)
        self.assistant.ask("unkeep 9999", announce=False)
        self.assertEqual(self._types(), before)
        self.assertEqual(before[rid], "temporary")

    def test_cleanup_dry_run_changes_nothing(self) -> None:
        rid = brain.save_exchange("q", "a", db_path=self.db)
        before = self._types()
        for phrase in ("cleanup", "cleanup --dry-run", "cleanup dry-run"):
            resp = self.assistant.ask(phrase, announce=False)
            self.assertEqual(resp.model, "cleanup")
        self.assertEqual(self._types(), before)
        self.assertIn(rid, self._types())

    def test_cleanup_delete_and_purge_route_arguments(self) -> None:
        with mock.patch("jarvis.ai.brain_cleanup_delete_exchange", return_value={"message": "d"}) as md, \
             mock.patch("jarvis.ai.brain_cleanup_purge_quarantined", return_value={"message": "p"}) as mp:
            self.assistant.ask("cleanup delete 7", announce=False)
            self.assistant.ask("cleanup purge q_1_x", announce=False)
        self.assertEqual(md.call_args.args, ("7",))
        self.assertEqual(mp.call_args.args, ("q_1_x",))

    def test_cleanup_delete_invalid_input_is_noop(self) -> None:
        rid = brain.save_exchange("q", "a", db_path=self.db)
        resp = self.assistant.ask("cleanup delete abc", announce=False)
        self.assertIn("No action taken", resp.text)
        self.assertIn(rid, self._types())

    def test_restore_routes_selection_and_none(self) -> None:
        with mock.patch("jarvis.ai.brain_restore_quarantined_item", return_value={"message": "r"}) as m:
            self.assistant.ask("restore", announce=False)
            self.assistant.ask("restore 2", announce=False)
        self.assertIsNone(m.call_args_list[0].args[0])
        self.assertEqual(m.call_args_list[1].args[0], "2")

    def test_restore_with_nothing_quarantined_is_noop(self) -> None:
        resp = self.assistant.ask("restore", announce=False)
        self.assertIn("No quarantined items", resp.text)

    def test_restore_cancellation_and_invalid_selection_are_noops(self) -> None:
        with tempfile.TemporaryDirectory() as bd:
            backup = Path(bd) / "b"
            (backup / "deleted_30_days").mkdir(parents=True)
            rid = brain.save_exchange("q", "a", db_path=self.db)
            with brain._connect_memory(self.db) as conn:
                row = conn.execute(
                    "SELECT id, time, question, answer, memory_type FROM memory WHERE id=?", (rid,)
                ).fetchone()
                brain._quarantine_and_delete_row(
                    conn, tuple(row), reason="t", confirmation_status="c", backup_root=backup
                )
            cancelled = brain.restore_quarantined_item(
                None, db_path=self.db, backup_dir=backup,
                input_fn=lambda _p: "", timeout_seconds=None, announce=False,
            )
            invalid = brain.restore_quarantined_item(
                "99", db_path=self.db, backup_dir=backup, timeout_seconds=None, announce=False
            )
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(invalid["status"], "invalid_selection")
        self.assertNotIn(rid, self._types())  # still quarantined, nothing restored


if __name__ == "__main__":
    unittest.main()

