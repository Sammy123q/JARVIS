"""Comprehensive Session 2 automated tests for JARVIS Memory Classification,
Redacted Exports, Manual Quarantine Deletion, Restore, Retention & Snapshot Recovery.

All tests execute on disposable temporary directories and disposable SQLite databases
with zero real API keys, zero Google credentials, and zero network calls.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import jarvis.brain as brain_module

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKUP_SCRIPT = REPO_ROOT / "backup_system" / "backup.py"


def _load_backup_module():
    mod_name = "_jarvis_test_s2_backup"
    spec = importlib.util.spec_from_file_location(mod_name, BACKUP_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def _make_disposable_project(base: Path) -> Path:
    proj = base / "proj"
    (proj / "src" / "jarvis").mkdir(parents=True, exist_ok=True)
    (proj / "protected_tests").mkdir(parents=True, exist_ok=True)
    (proj / "backup_system").mkdir(parents=True, exist_ok=True)
    (proj / "pyproject.toml").write_text("[project]\nname = 'jarvis-s2-demo'\n", encoding="utf-8")
    (proj / "README.md").write_text("# Session 2 Demo\n", encoding="utf-8")
    (proj / ".env.example").write_text("GEMINI_API_KEY=\nJARVIS_BACKUP_DIR=\n", encoding="utf-8")
    (proj / "src" / "jarvis" / "brain.py").write_text("def ok(): return True\n", encoding="utf-8")
    return proj


# ---------------------------------------------------------------------------
# 1. Lossless DB Migration on Populated DB & SQLite-Level Constraint Enforcement
# ---------------------------------------------------------------------------
def test_s2_migration_preserves_existing_rows_and_enforces_memory_type(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_memory.db"

    # Build a pre-Session-2 legacy DB (4 columns only, user_version=0, already holding 3 rows)
    with contextlib.closing(sqlite3.connect(db_file)) as conn:
        conn.execute(
            """
            CREATE TABLE memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                time TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO memory (time, question, answer) VALUES (?, ?, ?)",
            [
                ("2026-12-01 10:00:00 UTC", "Legacy Q1", "Legacy A1"),
                ("2026-12-02 10:00:00 UTC", "Legacy Q2", "Legacy A2"),
                ("2026-12-03 10:00:00 UTC", "Legacy Q3", "Legacy A3"),
            ],
        )
        conn.commit()

    # Open through JARVIS -> migrates losslessly without dropping rows
    detailed = brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)
    assert len(detailed) == 3
    assert [d["id"] for d in detailed] == [1, 2, 3]
    assert [d["question"] for d in detailed] == ["Legacy Q1", "Legacy Q2", "Legacy Q3"]
    assert all(d["memory_type"] == "temporary" for d in detailed)

    with contextlib.closing(sqlite3.connect(db_file)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        # Database-level CHECK/TRIGGER must reject any value outside ('permanent', 'temporary')
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO memory (time, question, answer, memory_type) VALUES ('t', 'q', 'a', 'invalid_type')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE memory SET memory_type = 'archived' WHERE id = 1")


# ---------------------------------------------------------------------------
# 2. keep / unkeep Single-Exchange Classification, Preview, Confirmation & Ambiguity
# ---------------------------------------------------------------------------
def test_s2_keep_unkeep_single_exchange_ambiguity_and_no_implicit_bulk(tmp_path: Path) -> None:
    db_file = tmp_path / "jarvis_memory.db"
    id1 = brain_module.save_exchange("Important decision about architecture", "Use SQLite online backup.", db_path=db_file)
    id2 = brain_module.save_exchange("Quick scratch question", "42", db_path=db_file)

    # Ambiguous / missing / nonexistent targets must do NOTHING
    for bad_cmd in ("keep", "keep all", "keep 1 2", "keep hello", "keep 999", "unkeep", "unkeep 999"):
        out = brain_module.ask(bad_cmd, db_path=db_file, announce=False, input_fn=lambda _p: "yes")
        assert "no changes made" in out.lower()

    rows = brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)
    assert all(r["memory_type"] == "temporary" for r in rows)

    # Declining `keep 1` leaves it temporary; prompt must include ID and redacted preview
    seen_prompts: list[str] = []

    def _decline(prompt: str) -> str:
        seen_prompts.append(prompt)
        return "no"

    out_declined = brain_module.ask(f"keep {id1}", db_path=db_file, announce=False, input_fn=_decline)
    assert "cancelled" in out_declined.lower()
    assert f"id={id1}" in seen_prompts[0]
    assert "Important decision" in seen_prompts[0]
    assert brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)[0]["memory_type"] == "temporary"

    # Confirming `keep 1` with 'yes' marks ONLY id1 permanent; id2 stays temporary (never whole conversation!)
    out_kept = brain_module.ask(f"keep {id1}", db_path=db_file, announce=False, input_fn=lambda _p: "yes")
    assert f"id={id1}" in out_kept and "permanent" in out_kept
    rows_after = {r["id"]: r["memory_type"] for r in brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)}
    assert rows_after == {id1: "permanent", id2: "temporary"}

    # `unkeep 1` with 'yes' returns id1 to temporary
    out_unkept = brain_module.ask(f"unkeep {id1}", db_path=db_file, announce=False, input_fn=lambda _p: "yes")
    assert "temporary" in out_unkept
    rows_unkept = {r["id"]: r["memory_type"] for r in brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)}
    assert rows_unkept == {id1: "temporary", id2: "temporary"}

    # Explicit opt-in `keep conversation` marks all permanent only after typing 'yes'
    out_bulk = brain_module.ask("keep conversation", db_path=db_file, announce=False, input_fn=lambda _p: "yes")
    assert "permanent" in out_bulk
    rows_bulk = {r["id"]: r["memory_type"] for r in brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)}
    assert rows_bulk == {id1: "permanent", id2: "permanent"}


# ---------------------------------------------------------------------------
# 3. Additions A & B: forget / forget all / summarize Protect Permanent Rows & Quarantine First
# ---------------------------------------------------------------------------
def test_s2_additions_a_and_b_forget_and_summarize_never_remove_permanent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "jarvis_memory.db"
    backup_dest = tmp_path / "gdrive_dest"

    id_perm = brain_module.save_exchange("Permanent spec", "Never delete automatically", memory_type="permanent", db_path=db_file)
    id_t1 = brain_module.save_exchange("Temp note 1", "Temp ans 1", memory_type="temporary", db_path=db_file)
    id_t2 = brain_module.save_exchange("Temp note 2", "Temp ans 2", memory_type="temporary", db_path=db_file)

    # Without JARVIS_BACKUP_DIR, forget MUST fail closed and touch zero rows
    monkeypatch.delenv("JARVIS_BACKUP_DIR", raising=False)
    out_no_dest = brain_module.ask("forget", db_path=db_file, announce=False, input_fn=lambda _p: "yes")
    assert "aborted" in out_no_dest.lower()
    assert len(brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)) == 3

    # With JARVIS_BACKUP_DIR set, declining forget leaves all 3 rows untouched
    monkeypatch.setenv("JARVIS_BACKUP_DIR", str(backup_dest))
    out_cancel = brain_module.ask("forget", db_path=db_file, announce=False, input_fn=lambda _p: "no")
    assert "cancelled" in out_cancel.lower()
    assert len(brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)) == 3

    # Approving forget removes ONLY temporary rows (quarantined first); permanent row MUST survive!
    out_ok = brain_module.ask("forget", db_path=db_file, announce=False, input_fn=lambda _p: "yes")
    assert "2 temporary exchange(s) quarantined" in out_ok
    remaining = brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)
    assert [r["id"] for r in remaining] == [id_perm]
    assert remaining[0]["memory_type"] == "permanent"
    assert len(list((backup_dest / "deleted_30_days").glob("quarantine_*.json"))) == 2
    assert {q["original_id"] for q in brain_module.list_quarantined_items(db_path=db_file)} == {id_t1, id_t2}

    # Add 2 more temp rows and test `summarize`: permanent row MUST NOT be removed, and 'no' keeps old temp rows
    brain_module.save_exchange("Temp 3", "Ans 3", memory_type="temporary", db_path=db_file)
    brain_module.save_exchange("Temp 4", "Ans 4", memory_type="temporary", db_path=db_file)

    fake_client = SimpleNamespace(
        interactions=SimpleNamespace(
            create=lambda **_kw: SimpleNamespace(id="s1", output_text="Short summary of temp rows.", steps=[])
        )
    )
    out_sum_no = brain_module.ask(
        "summarize",
        client=fake_client,
        db_path=db_file,
        announce=False,
        input_fn=lambda _p: "no",
    )
    assert "cancelled" in out_sum_no.lower()
    # Permanent row + 2 temp rows + 1 newly saved summary = 4 rows preserved!
    assert len(brain_module.load_recent_exchanges_detailed(limit=20, db_path=db_file)) == 4

    out_sum_yes = brain_module.ask(
        "summarize",
        client=fake_client,
        db_path=db_file,
        announce=False,
        input_fn=lambda _p: "yes",
    )
    assert "permanent exchange(s) preserved" in out_sum_yes
    after_sum = brain_module.load_recent_exchanges_detailed(limit=20, db_path=db_file)
    assert any(r["id"] == id_perm and r["memory_type"] == "permanent" for r in after_sum)
    assert any(r["question"] == "[Conversation Summary]" for r in after_sum)

    # `forget all` with 'yes' STILL preserves permanent rows
    out_fall = brain_module.ask("forget all", db_path=db_file, announce=False, input_fn=lambda _p: "yes")
    assert "permanent_preserved=1" in out_fall
    after_fall = brain_module.load_recent_exchanges_detailed(limit=20, db_path=db_file)
    assert [r["id"] for r in after_fall] == [id_perm]


# ---------------------------------------------------------------------------
# 4. Redacted Exports (permanent/, temporary/), Canary Secrets & Uncertainty Skip
# ---------------------------------------------------------------------------
def test_s2_redacted_exports_canary_secrets_and_uncertain_redaction_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bmod = _load_backup_module()
    proj = _make_disposable_project(tmp_path)
    db_file = proj / "src" / "jarvis" / "jarvis_memory.db"
    dest = tmp_path / "backup_dest"

    # Synthetic canary secrets (none are real credentials)
    canary_gkey = "AIza" + "Z" * 35
    canary_nv = "nvapi-" + "Q" * 32
    canary_gh = "ghp_" + "W" * 24
    canary_mail = "canary.user@example.invalid"
    canary_env_secret = "SYNTHETIC_ENV_TOKEN_VALUE_987654321"
    monkeypatch.setenv("JARVIS_CANARY_TEST_TOKEN", canary_env_secret)

    # Insert directly via SQLite to test backup.py's independent redaction even on raw DB rows
    with brain_module._connect_memory(db_file) as conn:
        conn.execute(
            "INSERT INTO memory (time, question, answer, memory_type) VALUES (?, ?, ?, ?)",
            (
                "2026-12-26 08:00:00 UTC",
                f"Perm key={canary_gkey} mail={canary_mail}",
                f"Stored token={canary_nv} env={canary_env_secret}",
                "permanent",
            ),
        )
        conn.execute(
            "INSERT INTO memory (time, question, answer, memory_type) VALUES (?, ?, ?, ?)",
            (
                "2026-12-26 08:05:00 UTC",
                f"Temp gh={canary_gh} password=SuperSecretCanary99",
                "Normal answer text",
                "temporary",
            ),
        )

    res = bmod.run_backup(project_root=proj, dest_dir=dest, db_path=db_file)
    assert res["ok"] is True
    assert (dest / "permanent").is_dir()
    assert (dest / "temporary").is_dir()
    assert (dest / "deleted_30_days").is_dir()

    perm_rel = res["exports"]["permanent"]["relative_path"]
    temp_rel = res["exports"]["temporary"]["relative_path"]
    assert perm_rel is not None and perm_rel.startswith("permanent/permanent_")
    assert temp_rel is not None and temp_rel.startswith("temporary/temporary_")
    assert res["exports"]["permanent"]["allowed_fields"] == list(bmod.EXPORT_ALLOWED_FIELDS)

    perm_txt = (dest / Path(*perm_rel.split("/"))).read_text(encoding="utf-8")
    temp_txt = (dest / Path(*temp_rel.split("/"))).read_text(encoding="utf-8")
    manifest_txt = Path(res["manifest_path"]).read_text(encoding="utf-8")
    log_txt = (dest / "logs" / "backup.log").read_text(encoding="utf-8")

    # Assert ZERO canary secrets appear anywhere in exports, manifests, or logs
    for canary in (canary_gkey, canary_nv, canary_gh, canary_mail, canary_env_secret, "SuperSecretCanary99"):
        assert canary not in perm_txt
        assert canary not in temp_txt
        assert canary not in manifest_txt
        assert canary not in log_txt
    assert "REDACTED" in perm_txt
    assert "REDACTED" in temp_txt

    # Both backup.py backupcheck and brain.py backupcheck must PASS
    chk = bmod.run_backupcheck(dest_dir=dest, project_root=proj, db_path=db_file)
    assert chk["ok"] is True
    monkeypatch.setenv("JARVIS_BACKUP_DIR", str(dest))
    assert "PASS" in brain_module.ask("backupcheck", announce=False)

    # Now insert an uncertain unredacted JWT-like blob in a temporary row -> temporary export MUST be SKIPPED
    uncertain_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJjYW5hcnlfMTIzIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    with brain_module._connect_memory(db_file) as conn:
        conn.execute(
            "INSERT INTO memory (time, question, answer, memory_type) VALUES (?, ?, ?, ?)",
            ("2026-12-26 08:10:00 UTC", f"Raw blob {uncertain_jwt}", "ack", "temporary"),
        )

    before_temp_files = set((dest / "temporary").iterdir())
    res2 = bmod.run_backup(project_root=proj, dest_dir=dest, db_path=db_file)
    assert res2["ok"] is True
    assert res2["exports"]["temporary"]["status"] == "skipped_redaction_uncertain"
    assert res2["exports"]["temporary"]["relative_path"] is None
    # ZERO new unredacted file written to temporary/
    assert set((dest / "temporary").iterdir()) == before_temp_files
    # And the uncertain JWT never appears in logs or manifest
    assert uncertain_jwt not in (dest / "logs" / "backup.log").read_text(encoding="utf-8")
    assert uncertain_jwt not in Path(res2["manifest_path"]).read_text(encoding="utf-8")
    assert "EXPORT_SKIPPED_REDACTION_UNCERTAIN" in (dest / "logs" / "backup.log").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. Cleanup Dry-Run, Manual Temp Delete, Quarantine, Audit Log & Restore
# ---------------------------------------------------------------------------
def test_s2_cleanup_dry_run_temp_delete_quarantine_audit_and_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "jarvis_memory.db"
    dest = tmp_path / "backup_dest"
    monkeypatch.setenv("JARVIS_BACKUP_DIR", str(dest))

    now = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=10)).strftime("%Y-%m-%d %H:%M:%S UTC")
    fresh_ts = (now - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S UTC")

    with brain_module._connect_memory(db_file) as conn:
        conn.execute(
            "INSERT INTO memory (id, time, question, answer, memory_type) VALUES (10, ?, ?, ?, 'temporary')",
            (old_ts, "Private old temporary question XYZ_PRIVATE_BODY", "Private old answer",),
        )
        conn.execute(
            "INSERT INTO memory (id, time, question, answer, memory_type) VALUES (11, ?, ?, ?, 'permanent')",
            (old_ts, "Old permanent question", "Old permanent answer"),
        )
        conn.execute(
            "INSERT INTO memory (id, time, question, answer, memory_type) VALUES (12, ?, ?, ?, 'temporary')",
            (fresh_ts, "Fresh temporary question", "Fresh temporary answer"),
        )

    # Dry-run lists ONLY old temporary row (#10), NOT permanent (#11) or fresh temp (#12), and changes NOTHING
    dry = brain_module.cleanup_dry_run(db_path=db_file, now_utc=now, announce=False)
    assert len(dry["proposals"]) == 1
    p = dry["proposals"][0]
    assert p["numeric_id"] == 10
    assert p["memory_type"] == "temporary"
    assert p["proposed_action"] == "QUARANTINE_AND_DELETE"
    assert "older than 7 days" in p["reason"]
    assert "forensic erasure" in dry["report"].lower()
    assert len(brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)) == 3

    # Approve deleting temporary exchange #10 with 'yes'
    del_res = brain_module.cleanup_delete_exchange(
        "10",
        db_path=db_file,
        input_fn=lambda _p: "yes",
        now_utc=now,
        announce=False,
    )
    assert del_res["ok"] is True
    qid = del_res["quarantine"]["quarantine_id"]

    # Active memory no longer has id=10; quarantine table & deleted_30_days/ archive preserve all fields & relationships
    active_ids = [r["id"] for r in brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)]
    assert active_ids == [11, 12]

    archive_path = dest / Path(*del_res["quarantine"]["archive_rel_path"].split("/"))
    assert archive_path.is_file()
    assert archive_path.with_suffix(".sha256").is_file()
    archived = json.loads(archive_path.read_text(encoding="utf-8"))
    assert archived["original_id"] == 10
    assert archived["memory_type"] == "temporary"
    assert archived["time"] == old_ts
    assert archived["relationships"]["next_exchange_id"] == 11

    # Audit log must record time, item_id, action, confirmation_status WITHOUT private content
    with contextlib.closing(sqlite3.connect(db_file)) as conn:
        audit_rows = conn.execute(
            "SELECT time_utc, item_id, action, confirmation_status, details FROM deletion_audit"
        ).fetchall()
    assert len(audit_rows) >= 1
    assert any(r[1] == "memory:10" and r[2] == "QUARANTINE_AND_DELETE" and r[3] == "confirmed_yes" for r in audit_rows)
    for r in audit_rows:
        assert "XYZ_PRIVATE_BODY" not in str(r)

    # Restore quarantined item #10 by picking '1' -> original ID, type, timestamps restored; quarantine copy kept!
    rest = brain_module.restore_quarantined_item(
        db_path=db_file,
        input_fn=lambda _p: "1",
        announce=False,
    )
    assert rest["ok"] is True
    assert rest["original_id"] == 10
    assert rest["memory_type"] == "temporary"

    restored_rows = {r["id"]: r for r in brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)}
    assert 10 in restored_rows
    assert restored_rows[10]["time"] == old_ts
    assert restored_rows[10]["memory_type"] == "temporary"
    assert "XYZ_PRIVATE_BODY" in restored_rows[10]["question"]
    # Quarantine copy on disk & in memory_quarantine MUST remain preserved after restore
    assert archive_path.is_file()
    assert any(q["quarantine_id"] == qid for q in brain_module.list_quarantined_items(db_path=db_file))


# ---------------------------------------------------------------------------
# 6. Permanent Double Confirmation, Cancellation, Timeout, Interrupt & 30-Day Purge
# ---------------------------------------------------------------------------
def test_s2_permanent_double_confirm_cancel_timeout_interrupt_and_30_day_purge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "jarvis_memory.db"
    dest = tmp_path / "backup_dest"
    monkeypatch.setenv("JARVIS_BACKUP_DIR", str(dest))

    now = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
    perm_id = brain_module.save_exchange("Critical permanent note", "Keep forever", memory_type="permanent", db_path=db_file)

    # 1. Step 1 declined ('no') -> no action
    r_no = brain_module.cleanup_delete_exchange(str(perm_id), db_path=db_file, input_fn=lambda _p: "no", announce=False)
    assert r_no["ok"] is False and r_no["status"] == "declined"

    # 2. Step 1 'yes', Step 2 wrong case 'delete' (must be exact 'DELETE') -> no action
    ans_wrong = iter(["yes", "delete"])
    r_wrong2 = brain_module.cleanup_delete_exchange(str(perm_id), db_path=db_file, input_fn=lambda _p: next(ans_wrong), announce=False)
    assert r_wrong2["ok"] is False and r_wrong2["status"] == "step2_declined"

    # 3. Interrupted confirmation (EOFError) -> no action
    def _interrupt(_p: str) -> str:
        raise EOFError("user cancelled")

    r_eof = brain_module.cleanup_delete_exchange(str(perm_id), db_path=db_file, input_fn=_interrupt, announce=False)
    assert r_eof["ok"] is False and r_eof["status"] == "interrupted"

    # 4. Timed-out confirmation (blocking input_fn exceeding timeout_seconds) -> no action
    def _slow_input(_p: str) -> str:
        time.sleep(0.3)
        return "yes"

    r_timeout = brain_module.cleanup_delete_exchange(
        str(perm_id),
        db_path=db_file,
        input_fn=_slow_input,
        timeout_seconds=0.05,
        announce=False,
    )
    assert r_timeout["ok"] is False and r_timeout["status"] == "timed_out"

    # Active permanent row must still be completely untouched after all failed/cancelled/timed-out attempts
    assert [r["id"] for r in brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)] == [perm_id]

    # 5. Exact double confirmation: 'yes' then 'DELETE' -> quarantined & deleted
    ans_ok = iter(["yes", "DELETE"])
    r_del = brain_module.cleanup_delete_exchange(
        str(perm_id),
        db_path=db_file,
        input_fn=lambda _p: next(ans_ok),
        now_utc=now,
        announce=False,
    )
    assert r_del["ok"] is True
    assert r_del["status"] == "confirmed_yes_DELETE"
    qid = r_del["quarantine"]["quarantine_id"]
    assert brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file) == []

    # 6. Restore permanent item -> restores exact original ID & permanent type!
    r_rest = brain_module.restore_quarantined_item(qid, db_path=db_file, announce=False)
    assert r_rest["ok"] is True
    assert r_rest["original_id"] == perm_id
    assert r_rest["memory_type"] == "permanent"

    # 7. Final removal before 30 days MUST be refused
    day_15 = now + timedelta(days=15)
    r_young = brain_module.cleanup_purge_quarantined(
        qid,
        db_path=db_file,
        input_fn=lambda _p: "yes",
        now_utc=day_15,
        announce=False,
    )
    assert r_young["ok"] is False and r_young["status"] == "too_young"

    # 8. After 30 days, dry-run lists it for final removal, and purge requires fresh 'yes' + exact 'DELETE'
    day_31 = now + timedelta(days=31)
    dry31 = brain_module.cleanup_dry_run(db_path=db_file, now_utc=day_31, announce=False)
    assert any(p["proposed_action"] == "LIST_FOR_FINAL_REMOVAL" and p["quarantine_id"] == qid for p in dry31["proposals"])

    purge_ans = iter(["yes", "DELETE"])
    r_purge = brain_module.cleanup_purge_quarantined(
        qid,
        db_path=db_file,
        input_fn=lambda _p: next(purge_ans),
        now_utc=day_31,
        announce=False,
    )
    assert r_purge["ok"] is True
    assert r_purge["status"] == "confirmed_yes_DELETE"


# ---------------------------------------------------------------------------
# 7. Restore Rejects Corrupt Archives and ID Conflicts (Never Overwrites!)
# ---------------------------------------------------------------------------
def test_s2_restore_rejects_corrupt_archive_and_id_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "jarvis_memory.db"
    dest = tmp_path / "backup_dest"
    monkeypatch.setenv("JARVIS_BACKUP_DIR", str(dest))

    ex_id = brain_module.save_exchange("Original text", "Original answer", memory_type="temporary", db_path=db_file)
    del_res = brain_module.cleanup_delete_exchange(str(ex_id), db_path=db_file, input_fn=lambda _p: "yes", announce=False)
    assert del_res["ok"] is True
    qid = del_res["quarantine"]["quarantine_id"]
    arch_path = dest / Path(*del_res["quarantine"]["archive_rel_path"].split("/"))
    orig_bytes = arch_path.read_bytes()

    # Case A: Corrupt archive bytes -> restore MUST abort cleanly
    arch_path.write_text("{corrupt json!!!", encoding="utf-8")
    r_corrupt = brain_module.restore_quarantined_item(qid, db_path=db_file, announce=False)
    assert r_corrupt["ok"] is False and r_corrupt["status"] == "corrupt_archive"
    assert brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file) == []

    # Restore valid archive bytes, then insert a conflicting active row with the SAME id
    arch_path.write_bytes(orig_bytes)
    with brain_module._connect_memory(db_file) as conn:
        conn.execute(
            "INSERT INTO memory (id, time, question, answer, memory_type) VALUES (?, '2026-12-26 12:00:00 UTC', 'Existing Q', 'Existing A', 'permanent')",
            (ex_id,),
        )

    # Case B: ID conflict -> restore MUST abort and NEVER overwrite the existing row
    r_conflict = brain_module.restore_quarantined_item(qid, db_path=db_file, announce=False)
    assert r_conflict["ok"] is False and r_conflict["status"] == "id_conflict"
    rows = brain_module.load_recent_exchanges_detailed(limit=10, db_path=db_file)
    assert len(rows) == 1
    assert rows[0]["question"] == "Existing Q"
    assert rows[0]["memory_type"] == "permanent"


# ---------------------------------------------------------------------------
# 8. Retention (24h/7d/4w, Missed, Duplicate, Low Disk) + Concurrent Backup + Separate-Folder DB Restore
# ---------------------------------------------------------------------------
def test_s2_retention_missed_duplicate_low_disk_concurrent_and_separate_folder_restore(
    tmp_path: Path,
) -> None:
    bmod = _load_backup_module()
    proj = _make_disposable_project(tmp_path)
    db_file = proj / "src" / "jarvis" / "jarvis_memory.db"
    dest = tmp_path / "ret_dest"

    # Seed permanent + temporary rows in disposable DB
    brain_module.save_exchange("Perm Q", "Perm A", memory_type="permanent", db_path=db_file)
    brain_module.save_exchange("Temp Q", "Temp A", memory_type="temporary", db_path=db_file)

    # Take 1 real backup first
    first = bmod.run_backup(project_root=proj, dest_dir=dest, db_path=db_file)
    assert first["ok"] is True

    # Test LOW DISK SPACE on run_backup: must abort cleanly without deleting or adding snapshots
    low_usage = lambda _p: SimpleNamespace(total=100_000, used=99_000, free=1_000)  # noqa: E731
    low_res = bmod.run_backup(
        project_root=proj,
        dest_dir=dest,
        db_path=db_file,
        min_free_bytes=50_000,
        disk_usage_fn=low_usage,
    )
    assert low_res["ok"] is False
    assert "low disk space" in low_res["error"].lower()
    assert len(list((dest / "manifests").glob("manifest_*.json"))) == 1

    # Test CONCURRENT BACKUP blocked by OS lock (SKIPPED_LOCKED, exit 2)
    lock_file = dest / "logs" / ".backup.lock"
    holder_code = (
        "import fcntl, os, sys, time\n"
        "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "print('LOCKED', flush=True)\n"
        "time.sleep(10)\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(lock_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "LOCKED"
        env = os.environ.copy()
        env["JARVIS_BACKUP_DIR"] = str(dest)
        conc = subprocess.run(
            [sys.executable, str(BACKUP_SCRIPT), "run", "--project-root", str(proj), "--db", str(db_file)],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert conc.returncode == 2
        assert "SKIPPED" in conc.stdout
    finally:
        holder.terminate()
        holder.wait(timeout=5)

    # Synthesize manifests across 4 distinct weeks, 7+ distinct days, 26 distinct hours + duplicate hour + missed gap
    ret_dest = tmp_path / "retention_synth_dest"
    (ret_dest / "manifests").mkdir(parents=True)
    base_now = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
    synthetic_dts: list[datetime] = [
        # 4 distinct weeks (oldest 3 weekly points + current week)
        base_now - timedelta(days=21),
        base_now - timedelta(days=14),
        base_now - timedelta(days=8),
        # 6 prior distinct days
        base_now - timedelta(days=6),
        base_now - timedelta(days=5),
        base_now - timedelta(days=4),
        base_now - timedelta(days=3),
        base_now - timedelta(days=2),
        base_now - timedelta(days=1),
    ]
    # Add 25 distinct hourly points (with an intentional 4-hour gap for missed-run detection!)
    for h in range(25):
        if h == 5:
            continue  # gap -> missed run!
        synthetic_dts.append(base_now - timedelta(hours=h))
    # Add a duplicate snapshot inside the exact same UTC hour as base_now
    synthetic_dts.append(base_now - timedelta(minutes=15))

    for idx, dt in enumerate(synthetic_dts):
        rid = f"{dt.strftime('%Y-%m-%dT%H-%M-%SZ')}_{idx:03d}"
        m_obj = {"run_id": rid, "timestamp_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ")}
        m_bytes = (json.dumps(m_obj, sort_keys=True) + "\n").encode("utf-8")
        (ret_dest / "manifests" / f"manifest_{rid}.json").write_bytes(m_bytes)
        (ret_dest / "manifests" / f"manifest_{rid}.sha256").write_text(
            f"{hashlib.sha256(m_bytes).hexdigest()}  manifest_{rid}.json\n",
            encoding="utf-8",
        )

    before_count = len(list((ret_dest / "manifests").glob("manifest_*.json")))
    rep = bmod.analyze_retention(
        dest_dir=ret_dest,
        project_root=proj,
        now_utc=base_now + timedelta(minutes=10),
        min_free_bytes=50_000,
        max_storage_bytes=1,  # force advisory proposal without deleting anything
        disk_usage_fn=low_usage,
    )
    assert rep["hourly_count"] == 24 and rep["hourly_target"] == 24
    assert rep["daily_count"] == 7 and rep["daily_target"] == 7
    assert rep["weekly_count"] == 4 and rep["weekly_target"] == 4
    assert rep["duplicate_runs"], "Expected duplicate run detection within same UTC hour"
    assert rep["missed_runs"], "Expected missed run gap detection"
    assert rep["low_disk"] is True
    assert rep["storage_large"] is True
    assert rep["proposed_manual_removals"], "Expected manual removal proposals when storage is large / low disk"
    # NEVER deletes automatically!
    assert len(list((ret_dest / "manifests").glob("manifest_*.json"))) == before_count

    # Final Step: Restore database snapshot into a SEPARATE test folder & verify SQLite integrity & schema
    restore_folder = tmp_path / "separate_restore_test"
    restore_folder.mkdir()
    snap_src = dest / Path(*first["database"]["relative_path"].split("/"))
    restored_db = restore_folder / "jarvis_memory.db"
    shutil.copy2(snap_src, restored_db)

    with contextlib.closing(sqlite3.connect(restored_db)) as conn:
        assert [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()] == ["ok"]
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {"memory", "memory_quarantine", "deletion_audit"}.issubset(tables)
        counts = dict(conn.execute("SELECT memory_type, COUNT(*) FROM memory GROUP BY memory_type").fetchall())
        assert counts == {"permanent": 1, "temporary": 1}

    hist = brain_module.format_history(limit=10, db_path=restored_db)
    assert "[permanent]" in hist and "Perm Q" in hist
    assert "[temporary]" in hist and "Temp Q" in hist
