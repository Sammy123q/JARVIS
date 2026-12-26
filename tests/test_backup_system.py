"""Comprehensive automated tests for JARVIS Session 1 Offline Backup System.

All tests run on disposable temporary directories and disposable SQLite databases
with zero real API keys, zero Google tokens, and zero network calls.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import json
import os
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import jarvis.brain as brain_module
from jarvis.ai import JarvisAssistant
from jarvis.config import JarvisConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKUP_SCRIPT = REPO_ROOT / "backup_system" / "backup.py"
BASELINE_FILE = REPO_ROOT / "protected_tests" / "backup_system_baseline.json"


def _load_backup_module():
    """Load standalone backup_system/backup.py dynamically for direct unit/integration testing."""
    mod_name = "_jarvis_test_standalone_backup"
    spec = importlib.util.spec_from_file_location(mod_name, BACKUP_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def _make_disposable_project(base: Path) -> tuple[Path, Path]:
    """Create a realistic disposable JARVIS project + disposable SQLite DB."""
    proj = base / "proj"
    (proj / "src" / "jarvis").mkdir(parents=True, exist_ok=True)
    (proj / "protected_tests").mkdir(parents=True, exist_ok=True)
    (proj / "tests").mkdir(parents=True, exist_ok=True)
    (proj / "backup_system").mkdir(parents=True, exist_ok=True)

    (proj / "pyproject.toml").write_text("[project]\nname = 'jarvis-demo'\n", encoding="utf-8")
    (proj / "README.md").write_text("# Disposable JARVIS Copy\n", encoding="utf-8")
    (proj / ".gitignore").write_text(".env\nbackups/\n", encoding="utf-8")
    (proj / ".env.example").write_text("GEMINI_API_KEY=\nJARVIS_BACKUP_DIR=\n", encoding="utf-8")
    (proj / "src" / "jarvis" / "__init__.py").write_text("__all__ = []\n", encoding="utf-8")
    (proj / "src" / "jarvis" / "brain.py").write_text("def ping() -> str:\n    return 'pong'\n", encoding="utf-8")
    (proj / "protected_tests" / "core_tests.py").write_text("# core tests stub\n", encoding="utf-8")
    (proj / "backup_system" / "backup.py").write_text("# standalone backup stub\n", encoding="utf-8")

    # Disposable live SQLite DB with explicit PRAGMA user_version
    db_file = proj / "src" / "jarvis" / "jarvis_memory.db"
    with contextlib.closing(sqlite3.connect(db_file)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA user_version = 7")
        conn.execute(
            "CREATE TABLE memory (id INTEGER PRIMARY KEY AUTOINCREMENT, time TEXT, question TEXT, answer TEXT)"
        )
        conn.execute(
            "INSERT INTO memory (time, question, answer) VALUES ('2026-01-01T00:00:00Z', 'hello', 'world')"
        )
        conn.commit()

    return proj, db_file


# ---------------------------------------------------------------------------
# 1. Database Backup While Source DB Is Open & Actively Written (LIVE local)
# ---------------------------------------------------------------------------
def test_database_backup_while_open_and_actively_written(tmp_path: Path) -> None:
    bmod = _load_backup_module()
    proj, db_file = _make_disposable_project(tmp_path)
    dest = tmp_path / "gdrive_backup_dest"

    stop_event = threading.Event()
    writes_completed = 0
    writer_errors: list[Exception] = []

    def _writer_loop() -> None:
        nonlocal writes_completed
        try:
            with contextlib.closing(sqlite3.connect(db_file, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout = 30000")
                i = 0
                while not stop_event.is_set() and i < 120:
                    conn.execute(
                        "INSERT INTO memory (time, question, answer) VALUES (?, ?, ?)",
                        ("2026-01-01T00:00:01Z", f"q-{i}", f"a-{i}"),
                    )
                    conn.commit()
                    writes_completed += 1
                    i += 1
                    time.sleep(0.002)
        except Exception as exc:  # pragma: no cover - asserted empty below
            writer_errors.append(exc)

    writer = threading.Thread(target=_writer_loop, daemon=True)
    writer.start()
    try:
        # Let writer commit a few rows before taking snapshot
        deadline = time.monotonic() + 2.0
        while writes_completed < 5 and time.monotonic() < deadline:
            time.sleep(0.005)
        result = bmod.run_backup(project_root=proj, dest_dir=dest, db_path=db_file)
    finally:
        stop_event.set()
        writer.join(timeout=5.0)

    assert not writer_errors, f"Writer thread failed: {writer_errors}"
    assert writes_completed >= 5
    assert result["ok"] is True
    assert result["status"] == "SUCCESS"

    # Layout check: database/, code/, manifests/, logs/
    for sub in ("database", "code", "manifests", "logs"):
        sub_path = dest / sub
        assert sub_path.is_dir()
        if os.name != "nt":
            assert stat.S_IMODE(sub_path.stat().st_mode) == 0o700

    # Manifest & companion .sha256 checks
    manifest_path = Path(result["manifest_path"])
    sha_path = manifest_path.with_suffix(".sha256")
    assert manifest_path.is_file()
    assert sha_path.is_file()
    if os.name != "nt":
        assert stat.S_IMODE(manifest_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(sha_path.stat().st_mode) == 0o600

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["timestamp_utc"].endswith("Z")
    db_meta = manifest["database"]
    assert db_meta["schema_version"] == 7
    assert "memory" in db_meta["tables"]
    assert db_meta["source_integrity_check"] == "ok"
    assert db_meta["snapshot_integrity_check"] == "ok"
    assert db_meta["size_bytes"] > 0

    snap_db = dest / Path(*db_meta["relative_path"].split("/"))
    assert snap_db.is_file()
    assert hashlib.sha256(snap_db.read_bytes()).hexdigest() == db_meta["sha256"]

    # Snapshot DB must open cleanly, pass PRAGMA integrity_check, and hold valid rows
    with contextlib.closing(sqlite3.connect(snap_db)) as conn:
        assert [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()] == ["ok"]
        row_count = conn.execute("SELECT COUNT(*) FROM memory").fetchone()[0]
        assert row_count >= 1


# ---------------------------------------------------------------------------
# 2. Source Snapshot Explicit Allowlist & Secret Exclusions
# ---------------------------------------------------------------------------
def test_source_snapshot_excludes_secrets_envs_caches_and_backups(tmp_path: Path) -> None:
    bmod = _load_backup_module()
    proj, db_file = _make_disposable_project(tmp_path)
    dest = tmp_path / "gdrive_backup_dest"

    # Plant synthetic secret / excluded fixtures across the disposable project
    fake_secret_val = "FAKE_SYNTHETIC_SECRET_VALUE_DO_NOT_COPY_99999"
    excluded_fixtures = [
        proj / ".env",
        proj / ".env.local",
        proj / ".env.production",
        proj / "api_secret.txt",
        proj / "client_secret.json",
        proj / "token.json",
        proj / "credentials.json",
        proj / "private.pem",
        proj / "tls.key",
        proj / ".venv" / "bin" / "python",
        proj / "src" / "jarvis" / "__pycache__" / "brain.cpython-312.pyc",
        proj / "src" / "jarvis" / "backups" / "brain_old.py",
        proj / "src" / "jarvis" / "reports" / "report_old.md",
        proj / "src" / "jarvis" / "jarvis_errors.log",
        proj / "other.db",
    ]
    for fixture in excluded_fixtures:
        fixture.parent.mkdir(parents=True, exist_ok=True)
        fixture.write_text(f"SECRET={fake_secret_val}\n", encoding="utf-8")

    result = bmod.run_backup(project_root=proj, dest_dir=dest, db_path=db_file)
    assert result["ok"] is True

    code_dir = dest / Path(*result["code"]["relative_path"].split("/"))
    copied_rels = sorted(
        p.relative_to(code_dir).as_posix() for p in code_dir.rglob("*") if p.is_file()
    )

    # Allowlisted files must be present (.env.example IS allowed; .env is NOT)
    assert "src/jarvis/brain.py" in copied_rels
    assert "pyproject.toml" in copied_rels
    assert ".env.example" in copied_rels

    # Excluded / secret fixtures must NEVER be copied
    for forbidden in (
        ".env",
        ".env.local",
        ".env.production",
        "api_secret.txt",
        "client_secret.json",
        "token.json",
        "credentials.json",
        "private.pem",
        "tls.key",
        ".venv/bin/python",
        "src/jarvis/__pycache__/brain.cpython-312.pyc",
        "src/jarvis/backups/brain_old.py",
        "src/jarvis/reports/report_old.md",
        "src/jarvis/jarvis_errors.log",
        "other.db",
        "src/jarvis/jarvis_memory.db",
    ):
        assert forbidden not in copied_rels

    # Verify synthetic secret value never appears in ANY copied file or manifest
    for copied_file in code_dir.rglob("*"):
        if copied_file.is_file():
            assert fake_secret_val not in copied_file.read_text(encoding="utf-8", errors="ignore")
    manifest_text = Path(result["manifest_path"]).read_text(encoding="utf-8")
    assert fake_secret_val not in manifest_text

    # Also verify defense-in-depth exclusion guard rejects secret entries even if passed to allowlist
    with pytest.raises(bmod.BackupError, match="exclusion policy"):
        bmod.backup_source_files(
            proj,
            dest / "code",
            "test_guard_run",
            backup_dest_root=dest,
            allowlist=(".env",),
        )


# ---------------------------------------------------------------------------
# 3. Symlink Escape, Path Traversal & Unsafe Destinations (incl. Addition B)
# ---------------------------------------------------------------------------
def test_rejects_symlinks_path_traversal_and_unsafe_destinations(tmp_path: Path) -> None:
    bmod = _load_backup_module()
    proj, db_file = _make_disposable_project(tmp_path)

    # Unset / empty destination
    with pytest.raises(bmod.BackupError, match="JARVIS_BACKUP_DIR"):
        bmod.resolve_and_validate_destination("", project_root=proj, db_path=db_file)

    # Path traversal in destination
    with pytest.raises(bmod.BackupError, match="traversal"):
        bmod.resolve_and_validate_destination(str(tmp_path / "a" / ".." / "b"), project_root=proj, db_path=db_file)

    # Destination inside project / equal to project / ancestor of project
    with pytest.raises(bmod.BackupError, match="strictly outside"):
        bmod.resolve_and_validate_destination(proj / "inside_backup", project_root=proj, db_path=db_file)
    with pytest.raises(bmod.BackupError, match="strictly outside"):
        bmod.resolve_and_validate_destination(proj, project_root=proj, db_path=db_file)
    with pytest.raises(bmod.BackupError, match="strictly outside"):
        bmod.resolve_and_validate_destination(tmp_path, project_root=proj, db_path=db_file)

    # Filesystem root & home directory root
    with pytest.raises(bmod.BackupError, match="filesystem root"):
        bmod.resolve_and_validate_destination(Path("/"), project_root=proj, db_path=db_file)
    with pytest.raises(bmod.BackupError, match="home directory root"):
        bmod.resolve_and_validate_destination(Path.home(), project_root=proj, db_path=db_file)

    # Addition B: Live SQLite DB inside JARVIS_BACKUP_DIR must be rejected
    gdrive_folder = tmp_path / "google_drive_folder"
    gdrive_folder.mkdir()
    live_db_in_drive = gdrive_folder / "jarvis_memory.db"
    live_db_in_drive.write_bytes(db_file.read_bytes())
    with pytest.raises(bmod.BackupError, match="live SQLite database"):
        bmod.resolve_and_validate_destination(gdrive_folder, project_root=proj, db_path=live_db_in_drive)

    # Symlink destination pointing elsewhere must be rejected
    real_outside = tmp_path / "real_outside"
    real_outside.mkdir()
    sym_dest = tmp_path / "symlink_dest"
    sym_dest.symlink_to(real_outside)
    with pytest.raises(bmod.BackupError, match="symlink"):
        bmod.resolve_and_validate_destination(sym_dest, project_root=proj, db_path=db_file)

    # Symlink inside project pointing outside project must be rejected during source snapshot
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("OUTSIDE_DATA", encoding="utf-8")
    escape_link = proj / "README.md"
    escape_link.unlink()
    escape_link.symlink_to(outside_secret)

    good_dest = tmp_path / "good_dest"
    res = bmod.run_backup(project_root=proj, dest_dir=good_dest, db_path=db_file)
    assert res["ok"] is False
    assert res["status"] == "FAILED"
    assert "symlink" in res["error"].lower()
    # Because staging failed before publish, NO orphan database snapshot or manifest may exist
    assert list((good_dest / "database").glob("*.db")) == []
    assert list((good_dest / "manifests").glob("manifest_*.json")) == []


# ---------------------------------------------------------------------------
# 4. Cross-Process Lock, No Overwrites, No Automatic Deletion
# ---------------------------------------------------------------------------
def test_cross_process_lock_prevents_concurrency_and_never_overwrites(tmp_path: Path) -> None:
    proj, db_file = _make_disposable_project(tmp_path)
    dest = tmp_path / "locked_dest"
    (dest / "logs").mkdir(parents=True, exist_ok=True)
    lock_file = dest / "logs" / ".backup.lock"

    # Hold OS lock from a separate Python child process
    holder_code = (
        "import fcntl, os, sys, time\n"
        "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "print('LOCKED', flush=True)\n"
        "time.sleep(15)\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(lock_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        ready_line = holder.stdout.readline().strip()
        assert ready_line == "LOCKED"

        env = os.environ.copy()
        env["JARVIS_BACKUP_DIR"] = str(dest)
        blocked = subprocess.run(
            [
                sys.executable,
                str(BACKUP_SCRIPT),
                "run",
                "--project-root",
                str(proj),
                "--db",
                str(db_file),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert blocked.returncode == 2
        assert "SKIPPED" in blocked.stdout
        log_lines = (dest / "logs" / "backup.log").read_text(encoding="utf-8").splitlines()
        assert any(json.loads(ln).get("status") == "SKIPPED_LOCKED" for ln in log_lines)
    finally:
        holder.terminate()
        holder.wait(timeout=5)

    # After lock is released, run two rapid sequential backups -> unique dated files, nothing overwritten or deleted
    env = os.environ.copy()
    env["JARVIS_BACKUP_DIR"] = str(dest)
    r1 = subprocess.run(
        [sys.executable, str(BACKUP_SCRIPT), "run", "--project-root", str(proj), "--db", str(db_file)],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    r2 = subprocess.run(
        [sys.executable, str(BACKUP_SCRIPT), "run", "--project-root", str(proj), "--db", str(db_file)],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert r1.returncode == 0, r1.stderr
    assert r2.returncode == 0, r2.stderr
    assert len(list((dest / "database").glob("*.db"))) == 2
    assert len(list((dest / "code").glob("snapshot_*"))) == 2
    assert len(list((dest / "manifests").glob("manifest_*.json"))) == 2


# ---------------------------------------------------------------------------
# 5. Corrupt Source DB Fails Cleanly Without Touching Existing Backups
# ---------------------------------------------------------------------------
def test_corrupt_source_db_fails_cleanly_without_touching_existing_backups(tmp_path: Path) -> None:
    bmod = _load_backup_module()
    proj, db_file = _make_disposable_project(tmp_path)
    dest = tmp_path / "dest_corrupt_test"

    good = bmod.run_backup(project_root=proj, dest_dir=dest, db_path=db_file)
    assert good["ok"] is True
    good_manifest = Path(good["manifest_path"])
    good_manifest_bytes = good_manifest.read_bytes()

    # Corrupt the live disposable database completely
    db_file.write_bytes(b"NOT A VALID SQLITE FILE CORRUPTED BYTES" * 20)

    failed = bmod.run_backup(project_root=proj, dest_dir=dest, db_path=db_file)
    assert failed["ok"] is False
    assert failed["status"] == "FAILED"

    # Existing backup files are untouched and no second manifest or orphan snapshot was created
    assert len(list((dest / "manifests").glob("manifest_*.json"))) == 1
    assert len(list((dest / "database").glob("*.db"))) == 1
    assert len(list((dest / "code").glob("snapshot_*"))) == 1
    assert good_manifest.read_bytes() == good_manifest_bytes

    # backupcheck still passes on the existing good backup AND honestly reports the logged FAILED run
    chk = bmod.run_backupcheck(dest_dir=dest, project_root=proj)
    assert chk["ok"] is True
    assert any("FAILED" in s for s in chk["skipped"])
    assert "consistency with this manifest, not cryptographic authenticity" in chk["report"]


# ---------------------------------------------------------------------------
# 6. backupcheck Detects Missing, Corrupt, Mismatched Files & Manifests
# ---------------------------------------------------------------------------
def test_backupcheck_catches_missing_modified_corrupt_and_wrong_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bmod = _load_backup_module()
    proj, db_file = _make_disposable_project(tmp_path)
    dest = tmp_path / "check_dest"

    # Case A: Unset JARVIS_BACKUP_DIR -> FAIL in both standalone backupcheck and brain.py backupcheck
    monkeypatch.delenv("JARVIS_BACKUP_DIR", raising=False)
    chk_unset = bmod.run_backupcheck(project_root=proj)
    assert chk_unset["ok"] is False
    assert chk_unset["missing"]
    brain_unset = brain_module.ask("backupcheck", announce=False)
    assert "FAIL" in brain_unset
    assert "not cryptographic authenticity" in brain_unset

    # Case B: Missing manifests in an empty destination -> FAIL
    dest.mkdir()
    chk_empty = bmod.run_backupcheck(dest_dir=dest, project_root=proj)
    assert chk_empty["ok"] is False
    assert chk_empty["missing"]

    # Create a real verified backup
    run_res = bmod.run_backup(project_root=proj, dest_dir=dest, db_path=db_file)
    assert run_res["ok"] is True
    manifest_path = Path(run_res["manifest_path"])
    sha_path = manifest_path.with_suffix(".sha256")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    db_snap = dest / Path(*manifest["database"]["relative_path"].split("/"))
    code_dir = dest / Path(*manifest["code"]["relative_path"].split("/"))
    copied_brain = code_dir / "src" / "jarvis" / "brain.py"

    # Case C: Healthy backup passes BOTH standalone backupcheck, brain.py backupcheck, and JarvisAssistant
    monkeypatch.setenv("JARVIS_BACKUP_DIR", str(dest))
    chk_ok = bmod.run_backupcheck(dest_dir=dest, project_root=proj)
    assert chk_ok["ok"] is True
    assert "PASS" in chk_ok["report"]
    assert "consistency with this manifest, not cryptographic authenticity" in chk_ok["report"]

    brain_ok = brain_module.ask("backupcheck", announce=False)
    assert "PASS" in brain_ok
    assert "consistency with this manifest, not cryptographic authenticity" in brain_ok

    cfg = JarvisConfig(data_dir=tmp_path / "jarvis_data", workspace_dir=tmp_path)
    assistant = JarvisAssistant(cfg)
    try:
        asst_resp = assistant.ask("backupcheck", announce=False)
        assert "PASS" in asst_resp.text
        assert asst_resp.model == "backupcheck"
    finally:
        assistant.shutdown()

    # Save originals so we can test each tamper mode cleanly
    orig_manifest_bytes = manifest_path.read_bytes()
    orig_sha_bytes = sha_path.read_bytes()
    orig_db_bytes = db_snap.read_bytes()
    orig_brain_bytes = copied_brain.read_bytes()

    # Case D: Modified code file (wrong file hash) -> FAIL
    copied_brain.write_text("# tampered\n", encoding="utf-8")
    chk_mod_code = bmod.run_backupcheck(dest_dir=dest, project_root=proj)
    assert chk_mod_code["ok"] is False
    assert any("hash mismatch" in m.lower() for m in chk_mod_code["mismatched"])
    assert "FAIL" in brain_module.ask("backupcheck", announce=False)
    copied_brain.write_bytes(orig_brain_bytes)

    # Case E: Unexpected extra file injected into code snapshot -> FAIL
    extra = code_dir / "injected.py"
    extra.write_text("print('hi')\n", encoding="utf-8")
    chk_extra = bmod.run_backupcheck(dest_dir=dest, project_root=proj)
    assert chk_extra["ok"] is False
    assert any("unexpected extra file" in m.lower() for m in chk_extra["mismatched"])
    extra.unlink()

    # Case F: Missing code file -> FAIL
    copied_brain.unlink()
    chk_miss_code = bmod.run_backupcheck(dest_dir=dest, project_root=proj)
    assert chk_miss_code["ok"] is False
    assert any("code snapshot file missing" in m.lower() for m in chk_miss_code["missing"])
    copied_brain.write_bytes(orig_brain_bytes)

    # Case G: Corrupt database snapshot (fails both hash & SQLite PRAGMA integrity_check) -> FAIL
    db_snap.write_bytes(b"corrupted sqlite database bytes" * 50)
    chk_corrupt_db = bmod.run_backupcheck(dest_dir=dest, project_root=proj)
    assert chk_corrupt_db["ok"] is False
    assert any("database snapshot hash mismatch" in m.lower() for m in chk_corrupt_db["mismatched"])
    assert any("corrupt sqlite" in c.lower() or "integrity_check" in c.lower() for c in chk_corrupt_db["corrupt"])
    brain_corrupt_db = brain_module.ask("backupcheck", announce=False)
    assert "FAIL" in brain_corrupt_db
    assert "Corrupt:" in brain_corrupt_db
    db_snap.write_bytes(orig_db_bytes)

    # Case H: Missing database snapshot -> FAIL
    db_snap.unlink()
    chk_miss_db = bmod.run_backupcheck(dest_dir=dest, project_root=proj)
    assert chk_miss_db["ok"] is False
    assert any("database snapshot missing" in m.lower() for m in chk_miss_db["missing"])
    db_snap.write_bytes(orig_db_bytes)

    # Case I: Modified manifest (wrong manifest hash) -> FAIL
    manifest_path.write_text(orig_manifest_bytes.decode("utf-8") + "\n", encoding="utf-8")
    chk_bad_mhash = bmod.run_backupcheck(dest_dir=dest, project_root=proj)
    assert chk_bad_mhash["ok"] is False
    assert any("manifest hash mismatch" in m.lower() for m in chk_bad_mhash["mismatched"])
    assert "FAIL" in brain_module.ask("backupcheck", announce=False)
    manifest_path.write_bytes(orig_manifest_bytes)

    # Case J: Missing manifest .sha256 -> FAIL
    sha_path.unlink()
    chk_miss_sha = bmod.run_backupcheck(dest_dir=dest, project_root=proj)
    assert chk_miss_sha["ok"] is False
    assert any("manifest hash file missing" in m.lower() for m in chk_miss_sha["missing"])
    sha_path.write_bytes(orig_sha_bytes)

    # Case K: Corrupt manifest JSON -> FAIL
    manifest_path.write_text("{not valid json", encoding="utf-8")
    chk_bad_json = bmod.run_backupcheck(dest_dir=dest, project_root=proj)
    assert chk_bad_json["ok"] is False
    assert any("corrupt manifest json" in c.lower() for c in chk_bad_json["corrupt"])
    manifest_path.write_bytes(orig_manifest_bytes)

    # Case L: Staleness warning when max_age_hours is exceeded
    chk_stale = bmod.run_backupcheck(dest_dir=dest, project_root=proj, max_age_hours=-1.0)
    assert chk_stale["ok"] is True
    assert any("missed" in w.lower() for w in chk_stale["warnings"])


# ---------------------------------------------------------------------------
# 7. Isolation, Protection, External Baseline & No Auto-Pruning (Additions A & C)
# ---------------------------------------------------------------------------
def test_isolation_no_imports_no_network_and_backup_system_protection(tmp_path: Path) -> None:
    # 1. No file in src/jarvis/ may import backup_system
    for py_file in (REPO_ROOT / "src" / "jarvis").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "backup_system", f"{py_file} imports backup_system!"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "backup_system", f"{py_file} imports backup_system!"

    # 2. backup_system/backup.py must make ZERO network imports (stdlib offline only)
    forbidden_net = {"urllib", "http", "socket", "requests", "httpx", "aiohttp", "ftplib", "smtplib"}
    b_tree = ast.parse(BACKUP_SCRIPT.read_text(encoding="utf-8"), filename=str(BACKUP_SCRIPT))
    for node in ast.walk(b_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_net
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in forbidden_net

    # 3. brain.py write helpers MUST refuse any target inside backup_system/
    target_in_backup_sys = brain_module.BACKUP_SYSTEM_DIR / "backup.py"
    with pytest.raises(PermissionError, match="backup_system"):
        brain_module._assert_not_protected_tests_path(target_in_backup_sys)
    with pytest.raises(PermissionError, match="backup_system"):
        brain_module._atomic_write_file(brain_module.BACKUP_SYSTEM_DIR / "evil.py", b"x")
    with pytest.raises(PermissionError, match="backup_system"):
        brain_module.backup_brain_file(backups_dir=brain_module.BACKUP_SYSTEM_DIR)
    with pytest.raises(PermissionError, match="backup_system"):
        brain_module.save_debate_report(
            problem="p",
            proposed_fix="def f(): pass",
            rounds=[],
            verdict="NOT_ALIGNED",
            open_disagreements=[],
            test_results="none",
            five_line_summary="1\n2\n3\n4\n5",
            reports_dir=brain_module.BACKUP_SYSTEM_DIR,
        )
    with pytest.raises(PermissionError, match="backup_system"):
        brain_module.log_runtime_error(RuntimeError("x"), error_log_path=brain_module.BACKUP_SYSTEM_DIR / "err.log")

    # 4. Self-repair AST validator rejects backup_system import and string references
    orig_node = ast.parse("def sample(x: int = 1) -> int:\n    return x\n").body[0]
    assert isinstance(orig_node, ast.FunctionDef)
    with pytest.raises(ValueError, match="Forbidden import"):
        brain_module._extract_and_validate_repair_function(
            "def sample(x: int = 1) -> int:\n    import backup_system\n    return x\n",
            "sample",
            orig_node,
        )
    with pytest.raises(ValueError, match="protected directories"):
        brain_module._extract_and_validate_repair_function(
            "def sample(x: int = 1) -> int:\n    p = 'backup_system/backup.py'\n    return len(p)\n",
            "sample",
            orig_node,
        )

    # 5. Isolated repair verification fails if backup_system/ changes during verification
    fake_backup_sys = tmp_path / "fake_backup_system"
    fake_backup_sys.mkdir()
    (fake_backup_sys / "backup.py").write_text("# original\n", encoding="utf-8")
    fake_protected = tmp_path / "fake_protected_tests"
    fake_protected.mkdir()
    candidate_src = "def sample(x: int = 1) -> int:\n    return x + 1\n"
    candidate_sha = hashlib.sha256(candidate_src.encode("utf-8")).hexdigest()

    def _tampering_subprocess(*_args, **_kwargs):
        (fake_backup_sys / "backup.py").write_text("# tampered during repair!\n", encoding="utf-8")
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="backup_system/ changed"):
        brain_module._verify_repair_copy_isolated(
            tmp_path / "brain_test.py",
            candidate_src,
            candidate_sha,
            "sample",
            subprocess_run_fn=_tampering_subprocess,
            protected_tests_dir=fake_protected,
            backup_system_dir=fake_backup_sys,
            run_protected_tests=False,
        )

    # 6. External baseline stored OUTSIDE backup_system/ matches backup_system/backup.py
    assert BASELINE_FILE.exists()
    assert not str(BASELINE_FILE.resolve()).startswith(str((REPO_ROOT / "backup_system").resolve()))
    baseline = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
    expected_sha = baseline["files"]["backup.py"]
    actual_sha = hashlib.sha256(BACKUP_SCRIPT.read_bytes()).hexdigest()
    assert actual_sha == expected_sha

    # 7. Addition A: automatic pruning in brain.py is permanently OFF
    assert brain_module.AUTO_PRUNE_BACKUPS is False
    bdir = tmp_path / "no_prune_backups"
    bdir.mkdir()
    for i in range(15):
        (bdir / f"brain_2026-01-01_00-00-{i:02d}_000000.py").write_text(f"# {i}\n", encoding="utf-8")
    brain_module._prune_backups_folder(bdir, max_keep=5)
    assert len(list(bdir.iterdir())) == 15
