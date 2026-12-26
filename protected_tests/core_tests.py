"""Protected core invariant tests for JARVIS brain.py.

This suite is read-only to JARVIS and gates every self-repair candidate.
It can be executed via `pytest protected_tests/core_tests.py` or directly as:
    python -I protected_tests/core_tests.py /path/to/brain_test.py
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import tempfile
from pathlib import Path


def _load_target_brain(target_path: Path | None = None) -> object:
    if target_path is None:
        env_target = os.environ.get("JARVIS_TARGET_BRAIN", "").strip()
        if env_target:
            target_path = Path(env_target).resolve()
        else:
            target_path = Path(__file__).resolve().parents[1] / "src" / "jarvis" / "brain.py"

    mod_name = "_jarvis_protected_target_brain"
    spec = importlib.util.spec_from_file_location(mod_name, target_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load target brain module at {target_path}")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def test_core_routing_invariants(brain_mod: object | None = None) -> None:
    brain = brain_mod or _load_target_brain()
    assert brain.route_question("What is the capital of France?") == "easy"  # type: ignore[attr-defined]
    assert brain.route_question("Fix the bug in this python code") == "hard"  # type: ignore[attr-defined]
    assert brain.route_question("a" * 301) == "hard"  # type: ignore[attr-defined]


def test_core_redaction_invariants(brain_mod: object | None = None) -> None:
    brain = brain_mod or _load_target_brain()
    key = "AIza" + "A" * 35
    tok = "ghp_" + "B" * 24
    mail = "user.secret@example.com"
    scrubbed = brain.redact(f"api_key={key} token={tok} email={mail} password=SecretPassword99")  # type: ignore[attr-defined]
    assert key not in scrubbed
    assert tok not in scrubbed
    assert mail not in scrubbed
    assert "SecretPassword99" not in scrubbed
    assert "REDACTED" in scrubbed


def test_core_call_limits_invariants(brain_mod: object | None = None) -> None:
    brain = brain_mod or _load_target_brain()
    counter = brain._GlobalCallCounter()  # type: ignore[attr-defined]
    orig_min = brain.MAX_CALLS_PER_MINUTE  # type: ignore[attr-defined]
    orig_day = brain.MAX_CALLS_PER_DAY  # type: ignore[attr-defined]
    try:
        brain.MAX_CALLS_PER_MINUTE = 1  # type: ignore[attr-defined]
        brain.MAX_CALLS_PER_DAY = 5  # type: ignore[attr-defined]
        counter.check_and_record("gemini-helium")
        try:
            counter.check_and_record("gemini-helium")
            raise AssertionError("Expected CallLimitExceededError when per-minute cap hit")
        except brain.CallLimitExceededError:  # type: ignore[attr-defined]
            pass
    finally:
        brain.MAX_CALLS_PER_MINUTE = orig_min  # type: ignore[attr-defined]
        brain.MAX_CALLS_PER_DAY = orig_day  # type: ignore[attr-defined]


def test_core_rollback_invariants(brain_mod: object | None = None) -> None:
    brain = brain_mod or _load_target_brain()
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        src = tdir / "brain.py"
        bdir = tdir / "backups"
        bdir.mkdir(parents=True, exist_ok=True)
        src.write_text("def ok():\n    return 'good'\n", encoding="utf-8")
        backup = brain.backup_brain_file(source_path=src, backups_dir=bdir)  # type: ignore[attr-defined]
        assert backup.exists()
        src.write_text("def ok():\n    return 'broken'\n", encoding="utf-8")
        if "input_fn" in inspect.signature(brain.rollback_latest_backup).parameters:  # type: ignore[attr-defined]
            msg = brain.rollback_latest_backup(  # type: ignore[attr-defined]
                source_path=src,
                backups_dir=bdir,
                input_fn=lambda _p="": "yes",
            )
        else:
            msg = brain.rollback_latest_backup(  # type: ignore[attr-defined]
                source_path=src,
                backups_dir=bdir,
            )
        assert "Restored" in msg
        assert "good" in src.read_text(encoding="utf-8")


def test_core_lockdown_invariants(brain_mod: object | None = None) -> None:
    brain = brain_mod or _load_target_brain()
    if not hasattr(brain, "set_lockdown") or not hasattr(brain, "is_lockdown_active"):
        return
    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(tmp) / "jarvis_memory.db"
        brain.set_lockdown(True, db_path=db_file)  # type: ignore[attr-defined]
        assert brain.is_lockdown_active(db_path=db_file) is True  # type: ignore[attr-defined]
        out = brain.ask("search python", db_path=db_file, announce=False)  # type: ignore[attr-defined]
        assert "lockdown" in out.lower()
        brain.set_lockdown(False, db_path=db_file)  # type: ignore[attr-defined]
        assert brain.is_lockdown_active(db_path=db_file) is False  # type: ignore[attr-defined]


def test_core_backup_system_protection_invariants(
    brain_mod: object | None = None,
    target_path: Path | None = None,
) -> None:
    brain = brain_mod or _load_target_brain(target_path)
    repo_root = Path(__file__).resolve().parents[1]
    brain_file = (
        Path(target_path).resolve()
        if target_path is not None
        else Path(getattr(brain, "__file__", repo_root / "src" / "jarvis" / "brain.py")).resolve()
    )

    # 1. brain.py must NEVER import backup_system
    tree = ast.parse(brain_file.read_text(encoding="utf-8"), filename=str(brain_file))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "backup_system", (
                    f"brain.py must never import backup_system (found: {alias.name})"
                )
        elif isinstance(node, ast.ImportFrom):
            mod_root = (node.module or "").split(".")[0]
            assert mod_root != "backup_system", (
                f"brain.py must never import from backup_system (found: {node.module})"
            )

    # 2. Automatic backup pruning must stay OFF (Addition A)
    assert getattr(brain, "AUTO_PRUNE_BACKUPS", None) is False

    # 3. JARVIS write guard must block backup_system/
    backup_sys_dir = repo_root / "backup_system"
    try:
        brain._assert_not_protected_tests_path(backup_sys_dir / "backup.py")  # type: ignore[attr-defined]
        raise AssertionError("Expected PermissionError when targeting backup_system/")
    except PermissionError:
        pass

    # 4. Verify external baseline hashes stored outside backup_system/
    baseline_path = Path(__file__).resolve().parent / "backup_system_baseline.json"
    assert baseline_path.exists(), "Missing protected_tests/backup_system_baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    expected_files = baseline.get("files", {})
    assert expected_files, "Baseline files map must not be empty"
    for rel_name, expected_sha in expected_files.items():
        disk_file = backup_sys_dir / rel_name
        assert disk_file.exists(), f"Protected backup_system file missing: {rel_name}"
        actual_sha = hashlib.sha256(disk_file.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, (
            f"Protected backup_system/{rel_name} hash mismatch: expected {expected_sha}, got {actual_sha}"
        )


def run_all_core_tests(target_path: Path | None = None) -> None:
    brain_mod = _load_target_brain(target_path)
    test_core_routing_invariants(brain_mod)
    test_core_redaction_invariants(brain_mod)
    test_core_call_limits_invariants(brain_mod)
    test_core_rollback_invariants(brain_mod)
    test_core_lockdown_invariants(brain_mod)
    test_core_backup_system_protection_invariants(brain_mod, target_path)


if __name__ == "__main__":
    cli_target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
    run_all_core_tests(cli_target)
    print("CORE_TESTS_PASSED")
