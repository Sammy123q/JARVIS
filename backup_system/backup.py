"""Standalone offline backup and verification tool for JARVIS.

Design invariants:
- Standalone standard-library script; src/jarvis/brain.py must NEVER import this module.
- Zero network calls, zero API keys, zero Google tokens (Google Drive Desktop syncs JARVIS_BACKUP_DIR).
- Never puts the live SQLite database inside JARVIS_BACKUP_DIR; only finished, verified snapshots go there.
- Never overwrites a dated backup and never deletes any existing backup automatically.
- Uses SQLite's online backup API + pre/post PRAGMA integrity_check, atomic writes, SHA-256 manifests,
  explicit source allowlist, symlink/traversal rejection, restrictive POSIX permissions, and cross-process locking.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants & Explicit Allowlist / Exclusion Rules
# ---------------------------------------------------------------------------
BACKUP_SUBDIRS: tuple[str, ...] = (
    "database",
    "code",
    "manifests",
    "logs",
    "permanent",
    "temporary",
    "deleted_30_days",
)
MANIFEST_VERSION: int = 2
EXPORT_ALLOWED_FIELDS: tuple[str, ...] = ("id", "time", "memory_type", "question", "answer")
RETENTION_HOURLY_TARGET: int = 24
RETENTION_DAILY_TARGET: int = 7
RETENTION_WEEKLY_TARGET: int = 4
DEFAULT_MIN_FREE_BYTES: int = 50 * 1024 * 1024  # 50 MiB minimum free disk guard
DEFAULT_MAX_STORAGE_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GiB advisory threshold (never auto-prunes)
HASH_AUTHENTICITY_NOTE: str = (
    "SHA-256 hashes prove consistency with this manifest, not cryptographic authenticity. "
    "File presence alone does not guarantee your backups are safe."
)

# Explicit allowlist of project source files copied into code/ snapshots.
# This is intentionally NOT a full machine backup.
ALLOWED_SOURCE_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "README.md",
    ".gitignore",
    ".env.example",
    "src/jarvis/__init__.py",
    "src/jarvis/__main__.py",
    "src/jarvis/ai.py",
    "src/jarvis/brain.py",
    "src/jarvis/cli.py",
    "src/jarvis/config.py",
    "src/jarvis/memory.py",
    "src/jarvis/tools.py",
    "src/jarvis/voice.py",
    "protected_tests/core_tests.py",
    "protected_tests/backup_system_baseline.json",
    "tests/test_jarvis.py",
    "tests/test_backup_system.py",
    "tests/test_backup_system_session2.py",
    "backup_system/backup.py",
)

# Defense-in-depth exclusions (never copied even if mistakenly passed)
_EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "backups",
        "reports",
        ".jarvis_data",
        "dist",
        "build",
    }
)

_EXCLUDED_FILE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".db",
        ".sqlite",
        ".sqlite3",
        ".db-wal",
        ".db-shm",
        ".log",
        ".key",
        ".pem",
        ".p12",
        ".pfx",
        ".jks",
        ".pyc",
        ".pyo",
    }
)

_EXCLUDED_SECRET_NAME_TOKENS: tuple[str, ...] = (
    "secret",
    "token",
    "credential",
    "password",
    "passwd",
    "apikey",
    "api_key",
    "private_key",
    "client_secret",
    "service_account",
)

_SENSITIVE_ENV_NAME_TOKENS: tuple[str, ...] = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASS",
    "AUTH",
    "TOPIC",
    "CRED",
    "PRIVATE",
    "WEBHOOK",
)

_LOG_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "REDACTED",
    ),
    (re.compile(r"AIza[0-9A-Za-z_-]{10,}"), "REDACTED"),
    (re.compile(r"nvapi-[0-9A-Za-z_-]{16,}"), "REDACTED"),
    (re.compile(r"AQ\.[0-9A-Za-z._-]{20,}"), "REDACTED"),
    (re.compile(r"ya29\.[0-9A-Za-z_-]{15,}"), "REDACTED"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "REDACTED"),
    (re.compile(r"\bsk-[0-9A-Za-z_-]{12,}"), "REDACTED"),
    (re.compile(r"\bgh[pousr]_[0-9A-Za-z]{16,}"), "REDACTED"),
    (re.compile(r"(https?://)([^/\s:@]+):([^/\s@]+)@"), r"\1REDACTED:REDACTED@"),
    (re.compile(r"([?&](?:api_?key|key|token|secret)=)([^&\s]+)", flags=re.IGNORECASE), r"\1REDACTED"),
    (re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}"), r"\1 REDACTED"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "REDACTED"),
    (
        re.compile(
            r"(?i)\b(api_?key|token|secret|password|passwd|credential|private_key)\s*([=:])\s*([^\s,;'\"]+)"
        ),
        r"\1\2REDACTED",
    ),
)

# Patterns indicating redaction may be incomplete / uncertain (fail-closed: skip export!)
_UNCERTAIN_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*(?:PRIVATE|SECRET|RSA|EC|OPENSSH)"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\b(?:CANARY_SECRET|UNREDACTED_SECRET|RAW_PRIVATE_KEY)[A-Za-z0-9_:-]*\b"),
    re.compile(r"\b[0-9a-fA-F]{48,}\b"),
    re.compile(r"(?i)\b(?:secret|token|password|passwd|api_?key|credential)\s*[=:]\s*(?!REDACTED\b)\S+"),
)


class BackupError(RuntimeError):
    """Base error raised when a backup safety or integrity invariant fails."""


class BackupLockedError(BackupError):
    """Raised when another backup process already holds the cross-process lock."""


# ---------------------------------------------------------------------------
# Helpers: Redaction, Permissions, Hashing, Path Safety, Cross-Process Lock
# ---------------------------------------------------------------------------
def _sensitive_env_values() -> list[str]:
    vals: list[str] = []
    for k, v in os.environ.items():
        if not v or len(v) < 8:
            continue
        upper_k = k.upper()
        if any(tok in upper_k for tok in _SENSITIVE_ENV_NAME_TOKENS):
            vals.append(v)
    return sorted(set(vals), key=len, reverse=True)


def _redact_log_text(text: str) -> str:
    cleaned = str(text)
    for pat, repl in _LOG_REDACT_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    for env_val in _sensitive_env_values():
        if env_val in cleaned:
            cleaned = cleaned.replace(env_val, "REDACTED")
    return cleaned


def _is_redaction_uncertain(redacted_text: str) -> str | None:
    """Return a reason string if redacted text still looks potentially unredacted, else None."""
    for pat in _UNCERTAIN_SECRET_PATTERNS:
        if pat.search(redacted_text):
            return "possible unredacted high-entropy token or credential fragment detected"
    for env_val in _sensitive_env_values():
        if env_val in redacted_text:
            return "sensitive environment variable value remained after redaction"
    return None


def _chmod_restrictive(path: Path, *, is_dir: bool = False) -> None:
    """Apply restrictive POSIX permissions (0700 dirs, 0600 files) where supported."""
    if os.name == "nt":
        return
    mode = 0o700 if is_dir else 0o600
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _has_traversal_parts(raw_path: str | Path) -> bool:
    raw_str = str(raw_path)
    parts = re.split(r"[\\/]+", raw_str)
    return ".." in parts


def _is_relative_to(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _check_path_within_root(candidate: Path, root: Path, *, label: str) -> Path:
    """Ensure `candidate` has no traversal, is not a symlink escaping `root`, and resolves inside `root`."""
    if _has_traversal_parts(candidate):
        raise BackupError(f"Rejected {label}: path traversal ('..') is forbidden ({candidate}).")
    resolved_root = root.resolve()
    # Walk relative parts to reject any symlink inside root that leaves root (or any symlink file)
    abs_cand = Path(os.path.abspath(str(candidate)))
    if not _is_relative_to(abs_cand, resolved_root):
        raise BackupError(f"Rejected {label}: path escapes root ({resolved_root}).")
    rel_parts = abs_cand.relative_to(resolved_root).parts
    walk = resolved_root
    for part in rel_parts:
        walk = walk / part
        if walk.is_symlink():
            resolved_target = walk.resolve()
            if not _is_relative_to(resolved_target, resolved_root):
                raise BackupError(
                    f"Rejected {label}: symlink '{walk}' points outside root '{resolved_root}'."
                )
            raise BackupError(f"Rejected {label}: symlink '{walk}' is not allowed in snapshots.")
    resolved_cand = abs_cand.resolve()
    if not _is_relative_to(resolved_cand, resolved_root):
        raise BackupError(f"Rejected {label}: resolved path escapes root '{resolved_root}'.")
    return resolved_cand


def is_excluded_source_path(rel_posix: str) -> bool:
    """Return True if a relative path matches any secret, cache, DB, log, or backup exclusion."""
    parts = [p for p in rel_posix.split("/") if p]
    if not parts:
        return True
    name = parts[-1]
    lower_name = name.lower()

    if any(p in _EXCLUDED_DIR_NAMES or p.lower() in _EXCLUDED_DIR_NAMES for p in parts[:-1]):
        return True
    if name in _EXCLUDED_DIR_NAMES or lower_name in _EXCLUDED_DIR_NAMES:
        return True
    # Exclude .env and .env.* EXCEPT .env.example
    if lower_name == ".env" or (lower_name.startswith(".env.") and lower_name != ".env.example"):
        return True
    if any(lower_name.endswith(sfx) for sfx in _EXCLUDED_FILE_SUFFIXES):
        return True
    if any(tok in lower_name for tok in _EXCLUDED_SECRET_NAME_TOKENS):
        return True
    return False


def resolve_and_validate_destination(
    dest_raw: str | Path | None,
    *,
    project_root: Path,
    db_path: Path | None = None,
) -> Path:
    """Validate JARVIS_BACKUP_DIR against traversal, symlinks, project overlap, and live DB overlap."""
    raw = str(dest_raw).strip() if dest_raw is not None else os.getenv("JARVIS_BACKUP_DIR", "").strip()
    if not raw:
        raise BackupError(
            "JARVIS_BACKUP_DIR environment variable is not set. "
            "Set JARVIS_BACKUP_DIR to a dedicated backup folder outside the project."
        )
    if _has_traversal_parts(raw):
        raise BackupError("Unsafe JARVIS_BACKUP_DIR: path traversal ('..') is forbidden.")

    expanded = Path(raw).expanduser()
    abs_dest = Path(os.path.abspath(str(expanded)))

    # Reject symlink on destination or any existing component inside destination path
    if abs_dest.is_symlink():
        raise BackupError(f"Unsafe JARVIS_BACKUP_DIR: destination must not be a symlink ({abs_dest}).")
    for ancestor in abs_dest.parents:
        if ancestor.is_symlink():
            # Reject symlinks anywhere under user home or project paths
            raise BackupError(f"Unsafe JARVIS_BACKUP_DIR: symlink component '{ancestor}' is forbidden.")

    resolved_dest = abs_dest.resolve()
    resolved_project = project_root.resolve()
    resolved_home = Path.home().resolve()

    # Reject filesystem root or home root directly
    if resolved_dest == resolved_dest.parent:
        raise BackupError("Unsafe JARVIS_BACKUP_DIR: filesystem root is forbidden.")
    if resolved_dest == resolved_home:
        raise BackupError(
            "Unsafe JARVIS_BACKUP_DIR: home directory root is forbidden; use a dedicated subfolder."
        )

    # Reject destination equal to, inside, or ancestor of project root
    if (
        resolved_dest == resolved_project
        or _is_relative_to(resolved_dest, resolved_project)
        or _is_relative_to(resolved_project, resolved_dest)
    ):
        raise BackupError(
            "Unsafe JARVIS_BACKUP_DIR: backup destination must be strictly outside the project directory "
            "(not equal to, inside, or an ancestor of the project)."
        )

    # Addition B: Never allow the live database to sit inside JARVIS_BACKUP_DIR (e.g. Google Drive folder)
    if db_path is not None:
        resolved_db = Path(os.path.abspath(str(db_path))).resolve()
        if resolved_dest == resolved_db.parent or _is_relative_to(resolved_db, resolved_dest):
            raise BackupError(
                "Unsafe JARVIS_BACKUP_DIR: live SQLite database must NEVER be inside the backup/Google Drive folder."
            )

    return resolved_dest


def _ensure_backup_layout(dest_dir: Path) -> dict[str, Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    _chmod_restrictive(dest_dir, is_dir=True)
    layout: dict[str, Path] = {}
    for sub in BACKUP_SUBDIRS:
        sub_path = dest_dir / sub
        if sub_path.is_symlink():
            raise BackupError(f"Unsafe backup layout: '{sub_path}' must not be a symlink.")
        sub_path.mkdir(parents=True, exist_ok=True)
        _chmod_restrictive(sub_path, is_dir=True)
        layout[sub] = sub_path
    return layout


class _CrossProcessLock:
    """Non-blocking OS-level cross-process file lock preventing concurrent backup runs."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self._fd: int | None = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.is_symlink():
            raise BackupError(f"Unsafe lock file: '{self.lock_path}' must not be a symlink.")
        flags = os.O_CREAT | os.O_RDWR
        fd = os.open(str(self.lock_path), flags, 0o600)
        _chmod_restrictive(self.lock_path, is_dir=False)
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise BackupLockedError(
                        "Another JARVIS backup process is already running (lock busy)."
                    ) from exc
            else:
                import fcntl

                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise BackupLockedError(
                        "Another JARVIS backup process is already running (lock busy)."
                    ) from exc

            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"pid={os.getpid()} utc={_utc_now_iso()}\n".encode("utf-8"))
            self._fd = fd
        except Exception:
            os.close(fd)
            raise

    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                with contextlib.suppress(OSError):
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> "_CrossProcessLock":
        self.acquire()
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()


def _atomic_write_new_file(target_path: Path, data: bytes) -> None:
    """Write `data` atomically to a guaranteed NEW file (never overwrites an existing file)."""
    if target_path.exists() or target_path.is_symlink():
        raise BackupError(f"Refusing to overwrite existing backup file: {target_path.name}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".tmp_{target_path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            tf.write(data)
            tf.flush()
            os.fsync(tf.fileno())
        _chmod_restrictive(tmp_path, is_dir=False)
        # Double-check target does not exist before move; use hardlink+unlink on POSIX to prevent overwrite
        if target_path.exists() or target_path.is_symlink():
            raise BackupError(f"Refusing to overwrite existing backup file: {target_path.name}")
        if os.name != "nt":
            os.link(tmp_path, target_path)
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, target_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _append_log_entry(logs_dir: Path, entry: dict[str, Any]) -> None:
    """Append a redacted UTC JSON-line log record to logs/backup.log."""
    log_file = logs_dir / "backup.log"
    if log_file.is_symlink():
        raise BackupError(f"Unsafe log file: '{log_file}' must not be a symlink.")
    safe_entry = {
        k: (_redact_log_text(v) if isinstance(v, str) else v)
        for k, v in entry.items()
    }
    line = json.dumps(safe_entry, sort_keys=True) + "\n"
    fd = os.open(str(log_file), os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
    try:
        os.write(fd, line.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    _chmod_restrictive(log_file, is_dir=False)


def _allocate_unique_run_id(layout: dict[str, Path], *, utc_dt: datetime | None = None) -> str:
    """Generate a unique UTC run ID guaranteed not to collide with any existing backup artifact."""
    now = utc_dt or datetime.now(timezone.utc)
    base_stamp = now.strftime("%Y-%m-%dT%H-%M-%SZ")
    pid = os.getpid()
    for seq in range(1, 10000):
        run_id = f"{base_stamp}_{pid}_{seq:03d}"
        db_cand = layout["database"] / f"jarvis_memory_{run_id}.db"
        code_cand = layout["code"] / f"snapshot_{run_id}"
        man_cand = layout["manifests"] / f"manifest_{run_id}.json"
        sha_cand = layout["manifests"] / f"manifest_{run_id}.sha256"
        if not any(p.exists() or p.is_symlink() for p in (db_cand, code_cand, man_cand, sha_cand)):
            return run_id
    raise BackupError("Unable to allocate a unique backup run ID without collision.")


# ---------------------------------------------------------------------------
# Database Snapshot (SQLite Online Backup API + Pre/Post Integrity Checks)
# ---------------------------------------------------------------------------
def _sqlite_integrity_and_schema(db_file: Path) -> tuple[str, int, list[str]]:
    """Run PRAGMA integrity_check and inspect user_version & table list read-only."""
    uri = f"file:{db_file.resolve().as_posix()}?mode=ro"
    with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=15.0)) as conn:
        integrity_rows = conn.execute("PRAGMA integrity_check").fetchall()
        integrity_vals = [str(r[0]) for r in integrity_rows]
        integrity_result = "ok" if integrity_vals == ["ok"] else "; ".join(integrity_vals)

        ver_row = conn.execute("PRAGMA user_version").fetchone()
        user_version = int(ver_row[0]) if ver_row else 0

        tables = sorted(
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        )
    return integrity_result, user_version, tables


def _publish_new_file(tmp_path: Path, final_path: Path, *, label: str) -> None:
    """Atomically move `tmp_path` to `final_path` without ever overwriting an existing file."""
    if final_path.exists() or final_path.is_symlink():
        raise BackupError(f"Refusing to overwrite existing {label}: {final_path.name}")
    if os.name != "nt":
        os.link(tmp_path, final_path)
        tmp_path.unlink(missing_ok=True)
    else:
        os.replace(tmp_path, final_path)


def _stage_database_backup(
    source_db: Path,
    db_dest_dir: Path,
    run_id: str,
    *,
    project_root: Path,
    backup_dest_root: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    """Validate source DB, create online SQLite snapshot in a temp file, validate & hash it."""
    if _has_traversal_parts(source_db):
        raise BackupError(f"Rejected source database path with traversal: {source_db}")
    abs_db = Path(os.path.abspath(str(source_db)))
    if abs_db.is_symlink():
        raise BackupError(f"Rejected source database symlink: {abs_db}")
    resolved_project = project_root.resolve()
    if _is_relative_to(abs_db, resolved_project):
        resolved_db = _check_path_within_root(abs_db, resolved_project, label="source database")
    else:
        for ancestor in abs_db.parents:
            if ancestor.is_symlink():
                raise BackupError(f"Rejected source database symlink ancestor: {ancestor}")
        resolved_db = abs_db.resolve()

    if _is_relative_to(resolved_db, backup_dest_root.resolve()):
        raise BackupError(
            "Unsafe database location: live SQLite database must NEVER live inside JARVIS_BACKUP_DIR."
        )
    if not resolved_db.exists() or not resolved_db.is_file():
        raise BackupError(f"Source database does not exist: {resolved_db}")

    # Step 1: Check source SQLite integrity BEFORE snapshotting
    try:
        src_integrity, _src_user_version, _src_tables = _sqlite_integrity_and_schema(resolved_db)
    except sqlite3.Error as exc:
        raise BackupError(f"Source database failed SQLite open/integrity check: {exc}") from exc

    if src_integrity != "ok":
        raise BackupError(f"Source database failed PRAGMA integrity_check: {src_integrity}")

    final_name = f"{resolved_db.stem}_{run_id}.db"
    final_path = db_dest_dir / final_name
    if final_path.exists() or final_path.is_symlink():
        raise BackupError(f"Refusing to overwrite existing database snapshot: {final_name}")

    # Step 2: Online snapshot via SQLite backup API into a hidden temp file
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=db_dest_dir,
            prefix=f".tmp_{resolved_db.stem}_",
            suffix=".db.tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
        _chmod_restrictive(tmp_path, is_dir=False)

        with (
            contextlib.closing(sqlite3.connect(resolved_db, timeout=30.0)) as src_conn,
            contextlib.closing(sqlite3.connect(tmp_path, timeout=30.0)) as dst_conn,
        ):
            src_conn.backup(dst_conn)
            dst_conn.commit()

        # Step 3: Validate the snapshot copy before publishing
        snap_integrity, snap_user_version, snap_tables = _sqlite_integrity_and_schema(tmp_path)
        if snap_integrity != "ok":
            raise BackupError(f"Snapshot failed PRAGMA integrity_check: {snap_integrity}")

        snap_hash = _sha256_file(tmp_path)
        snap_size = tmp_path.stat().st_size
        _chmod_restrictive(tmp_path, is_dir=False)

        meta = {
            "filename": final_name,
            "relative_path": f"database/{final_name}",
            "source_name": resolved_db.name,
            "timestamp_utc": _utc_now_iso(),
            "schema_version": snap_user_version,
            "tables": snap_tables,
            "size_bytes": snap_size,
            "sha256": snap_hash,
            "source_integrity_check": src_integrity,
            "snapshot_integrity_check": snap_integrity,
        }
        staged = tmp_path
        tmp_path = None
        return staged, final_path, meta
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def backup_database(
    source_db: Path,
    db_dest_dir: Path,
    run_id: str,
    *,
    project_root: Path,
    backup_dest_root: Path,
) -> dict[str, Any]:
    """Check source SQLite integrity, take an online SQLite backup to a temp file, validate, hash, and move atomically."""
    tmp_path, final_path, meta = _stage_database_backup(
        source_db,
        db_dest_dir,
        run_id,
        project_root=project_root,
        backup_dest_root=backup_dest_root,
    )
    try:
        _publish_new_file(tmp_path, final_path, label="database snapshot")
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return meta


# ---------------------------------------------------------------------------
# Source Snapshot (Explicit Allowlist + Exclusion Guard + Per-File Hashes)
# ---------------------------------------------------------------------------
def _stage_source_files(
    project_root: Path,
    code_dest_dir: Path,
    run_id: str,
    *,
    backup_dest_root: Path,
    allowlist: tuple[str, ...] = ALLOWED_SOURCE_FILES,
) -> tuple[Path, Path, dict[str, Any]]:
    """Copy explicitly allowlisted source files into a staging directory and verify per-file hashes."""
    resolved_project = project_root.resolve()
    resolved_dest = backup_dest_root.resolve()

    folder_name = f"snapshot_{run_id}"
    final_folder = code_dest_dir / folder_name
    if final_folder.exists() or final_folder.is_symlink():
        raise BackupError(f"Refusing to overwrite existing code snapshot folder: {folder_name}")

    staging_dir: Path | None = Path(tempfile.mkdtemp(prefix=f".tmp_code_{run_id}_", dir=code_dest_dir))
    _chmod_restrictive(staging_dir, is_dir=True)
    copied_files: list[dict[str, Any]] = []
    skipped_missing: list[str] = []

    try:
        for rel_posix in allowlist:
            if _has_traversal_parts(rel_posix):
                raise BackupError(f"Allowlist entry contains path traversal: {rel_posix}")
            if is_excluded_source_path(rel_posix):
                raise BackupError(f"Allowlist entry violates exclusion policy: {rel_posix}")

            src_candidate = resolved_project / Path(*rel_posix.split("/"))
            if not src_candidate.exists() and not src_candidate.is_symlink():
                skipped_missing.append(rel_posix)
                continue

            # Reject symlinks (especially symlinks leaving project root)
            src_resolved = _check_path_within_root(
                src_candidate, resolved_project, label=f"source file '{rel_posix}'"
            )
            if _is_relative_to(src_resolved, resolved_dest):
                raise BackupError(f"Source file '{rel_posix}' lies inside backup destination.")
            if not src_resolved.is_file():
                raise BackupError(f"Allowlisted source path is not a regular file: {rel_posix}")

            src_hash = _sha256_file(src_resolved)
            dst_file = staging_dir / Path(*rel_posix.split("/"))
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            _chmod_restrictive(dst_file.parent, is_dir=True)
            shutil.copy2(src_resolved, dst_file)
            _chmod_restrictive(dst_file, is_dir=False)

            dst_hash = _sha256_file(dst_file)
            if dst_hash != src_hash:
                raise BackupError(f"Hash mismatch while copying source file '{rel_posix}'.")

            copied_files.append(
                {
                    "relative_path": rel_posix,
                    "size_bytes": dst_file.stat().st_size,
                    "sha256": dst_hash,
                }
            )

        if not copied_files:
            raise BackupError("No allowlisted source files were found to snapshot.")

        meta = {
            "folder_name": folder_name,
            "relative_path": f"code/{folder_name}",
            "file_count": len(copied_files),
            "files": copied_files,
            "skipped_allowlist_missing": skipped_missing,
        }
        staged = staging_dir
        staging_dir = None
        return staged, final_folder, meta
    finally:
        if staging_dir is not None and staging_dir.exists():
            with contextlib.suppress(OSError):
                shutil.rmtree(staging_dir)


def backup_source_files(
    project_root: Path,
    code_dest_dir: Path,
    run_id: str,
    *,
    backup_dest_root: Path,
    allowlist: tuple[str, ...] = ALLOWED_SOURCE_FILES,
) -> dict[str, Any]:
    """Copy explicitly allowlisted source files into a new dated folder under code/ with per-file hashes."""
    staging_dir, final_folder, meta = _stage_source_files(
        project_root,
        code_dest_dir,
        run_id,
        backup_dest_root=backup_dest_root,
        allowlist=allowlist,
    )
    try:
        if final_folder.exists() or final_folder.is_symlink():
            raise BackupError(f"Refusing to overwrite existing code snapshot folder: {final_folder.name}")
        os.rename(staging_dir, final_folder)
        _chmod_restrictive(final_folder, is_dir=True)
    except Exception:
        if staging_dir.exists():
            with contextlib.suppress(OSError):
                shutil.rmtree(staging_dir)
        raise
    return meta


# ---------------------------------------------------------------------------
# Redacted Text Exports (`permanent/` & `temporary/`, Allowlist + Fail-Closed)
# ---------------------------------------------------------------------------
def _stage_memory_text_exports(
    snapshot_db_path: Path,
    layout: dict[str, Path],
    run_id: str,
) -> tuple[list[tuple[Path, Path]], dict[str, Any]]:
    """Export redacted permanent & temporary memory rows as separate dated text files.

    Uses strictly `EXPORT_ALLOWED_FIELDS`. If redaction is uncertain for a bucket,
    skips writing that export completely (never saves an unredacted file) and logs cleanly.
    """
    ro_uri = f"file:{snapshot_db_path.resolve().as_posix()}?mode=ro"
    grouped: dict[str, list[dict[str, Any]]] = {"permanent": [], "temporary": []}

    with contextlib.closing(sqlite3.connect(ro_uri, uri=True, timeout=15.0)) as conn:
        tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        if "memory" in tables:
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(memory)").fetchall()}
            has_mem_type = "memory_type" in cols
            if has_mem_type:
                rows = conn.execute(
                    "SELECT id, time, memory_type, question, answer FROM memory ORDER BY id ASC"
                ).fetchall()
            else:
                rows = [
                    (r[0], r[1], "temporary", r[2], r[3])
                    for r in conn.execute(
                        "SELECT id, time, question, answer FROM memory ORDER BY id ASC"
                    ).fetchall()
                ]
            for r in rows:
                mtype = str(r[2]).strip().lower()
                if mtype not in grouped:
                    mtype = "temporary"
                # Strictly allowlisted fields only (EXPORT_ALLOWED_FIELDS)
                grouped[mtype].append(
                    {
                        "id": int(r[0]),
                        "time": str(r[1]),
                        "memory_type": mtype,
                        "question": str(r[3]),
                        "answer": str(r[4]),
                    }
                )

    staged_files: list[tuple[Path, Path]] = []
    exports_meta: dict[str, Any] = {}

    try:
        for bucket in ("permanent", "temporary"):
            bucket_rows = grouped[bucket]
            dest_dir = layout[bucket]
            final_name = f"{bucket}_{run_id}.txt"
            final_path = dest_dir / final_name
            if final_path.exists() or final_path.is_symlink():
                raise BackupError(f"Refusing to overwrite existing {bucket} export: {final_name}")

            lines = [
                f"# JARVIS Redacted Memory Export ({bucket.upper()})",
                f"# run_id={run_id} | generated_utc={_utc_now_iso()} | allowed_fields={','.join(EXPORT_ALLOWED_FIELDS)}",
                f"# exchange_count={len(bucket_rows)}",
                "",
            ]
            uncertain_reason: str | None = None
            for item in bucket_rows:
                try:
                    safe_fields = {
                        field: _redact_log_text(str(item[field]))
                        for field in EXPORT_ALLOWED_FIELDS
                    }
                except Exception:
                    uncertain_reason = "redaction error encountered"
                    break

                rendered_entry = (
                    f"--- Exchange id={safe_fields['id']} ---\n"
                    f"time: {safe_fields['time']}\n"
                    f"memory_type: {safe_fields['memory_type']}\n"
                    f"question: {safe_fields['question']}\n"
                    f"answer: {safe_fields['answer']}\n"
                )
                check_reason = _is_redaction_uncertain(rendered_entry)
                if check_reason is not None:
                    uncertain_reason = check_reason
                    break
                lines.append(rendered_entry)

            if uncertain_reason is not None:
                # Fail closed: NEVER write an unredacted or uncertain export file!
                _append_log_entry(
                    layout["logs"],
                    {
                        "timestamp_utc": _utc_now_iso(),
                        "run_id": run_id,
                        "status": "EXPORT_SKIPPED_REDACTION_UNCERTAIN",
                        "bucket": bucket,
                        "reason": uncertain_reason,
                    },
                )
                exports_meta[bucket] = {
                    "status": "skipped_redaction_uncertain",
                    "reason": uncertain_reason,
                    "allowed_fields": list(EXPORT_ALLOWED_FIELDS),
                    "exchange_count": len(bucket_rows),
                    "relative_path": None,
                    "sha256": None,
                    "size_bytes": 0,
                }
                continue

            full_text = "\n".join(lines).rstrip() + "\n"
            final_check = _is_redaction_uncertain(full_text)
            if final_check is not None:
                _append_log_entry(
                    layout["logs"],
                    {
                        "timestamp_utc": _utc_now_iso(),
                        "run_id": run_id,
                        "status": "EXPORT_SKIPPED_REDACTION_UNCERTAIN",
                        "bucket": bucket,
                        "reason": final_check,
                    },
                )
                exports_meta[bucket] = {
                    "status": "skipped_redaction_uncertain",
                    "reason": final_check,
                    "allowed_fields": list(EXPORT_ALLOWED_FIELDS),
                    "exchange_count": len(bucket_rows),
                    "relative_path": None,
                    "sha256": None,
                    "size_bytes": 0,
                }
                continue

            payload_bytes = full_text.encode("utf-8")
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=dest_dir,
                prefix=f".tmp_{bucket}_",
                suffix=".txt.tmp",
                delete=False,
            ) as tf:
                tmp_path = Path(tf.name)
                tf.write(payload_bytes)
                tf.flush()
                os.fsync(tf.fileno())
            _chmod_restrictive(tmp_path, is_dir=False)
            staged_files.append((tmp_path, final_path))

            exports_meta[bucket] = {
                "status": "exported",
                "allowed_fields": list(EXPORT_ALLOWED_FIELDS),
                "exchange_count": len(bucket_rows),
                "relative_path": f"{bucket}/{final_name}",
                "sha256": _sha256_bytes(payload_bytes),
                "size_bytes": len(payload_bytes),
            }
        return staged_files, exports_meta
    except Exception:
        for tmp_p, _ in staged_files:
            with contextlib.suppress(OSError):
                tmp_p.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Full Backup Orchestrator
# ---------------------------------------------------------------------------
def run_backup(
    *,
    project_root: Path | None = None,
    dest_dir: str | Path | None = None,
    db_path: Path | None = None,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    disk_usage_fn: Any = shutil.disk_usage,
) -> dict[str, Any]:
    """Execute one atomic, locked, integrity-checked database + source + redacted export backup run."""
    resolved_project = (
        Path(project_root).resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[1]
    )
    resolved_db = (
        Path(db_path)
        if db_path is not None
        else (resolved_project / "src" / "jarvis" / "jarvis_memory.db")
    )

    try:
        resolved_dest = resolve_and_validate_destination(
            dest_dir,
            project_root=resolved_project,
            db_path=resolved_db,
        )
        layout = _ensure_backup_layout(resolved_dest)
    except (BackupError, OSError) as exc:
        safe_err = _redact_log_text(f"{exc.__class__.__name__}: {exc}")
        return {
            "ok": False,
            "status": "FAILED",
            "error": safe_err,
        }

    lock_file = layout["logs"] / ".backup.lock"
    started_utc = _utc_now_iso()
    db_tmp: Path | None = None
    code_tmp: Path | None = None
    export_tmps: list[tuple[Path, Path]] = []
    try:
        with _CrossProcessLock(lock_file):
            # Low disk space guard BEFORE writing any snapshot files (never deletes existing backups)
            if min_free_bytes > 0:
                usage = disk_usage_fn(resolved_dest)
                free_bytes = int(usage.free) if hasattr(usage, "free") else int(usage[2])
                if free_bytes < min_free_bytes:
                    raise BackupError(
                        f"Low disk space on backup destination: {free_bytes} bytes free "
                        f"(minimum required: {min_free_bytes} bytes). "
                        "Backup aborted cleanly without modifying or deleting existing backups."
                    )

            run_id = _allocate_unique_run_id(layout)

            # Stage ALL artifacts (DB + code + redacted text exports) before publishing any
            db_tmp, db_final, db_meta = _stage_database_backup(
                resolved_db,
                layout["database"],
                run_id,
                project_root=resolved_project,
                backup_dest_root=resolved_dest,
            )
            code_tmp, code_final, code_meta = _stage_source_files(
                resolved_project,
                layout["code"],
                run_id,
                backup_dest_root=resolved_dest,
            )
            export_tmps, exports_meta = _stage_memory_text_exports(
                db_tmp,
                layout,
                run_id,
            )

            finished_utc = _utc_now_iso()
            manifest_name = f"manifest_{run_id}.json"
            manifest_sha_name = f"manifest_{run_id}.sha256"
            manifest_obj: dict[str, Any] = {
                "manifest_version": MANIFEST_VERSION,
                "run_id": run_id,
                "timestamp_utc": finished_utc,
                "started_utc": started_utc,
                "status": "ok",
                "database": db_meta,
                "code": code_meta,
                "exports": exports_meta,
                "authenticity_note": HASH_AUTHENTICITY_NOTE,
            }
            manifest_bytes = (json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
            manifest_sha = _sha256_bytes(manifest_bytes)

            # Publish atomically (never overwriting any existing dated backup)
            _publish_new_file(db_tmp, db_final, label="database snapshot")
            db_tmp = None

            if code_final.exists() or code_final.is_symlink():
                raise BackupError(f"Refusing to overwrite existing code snapshot folder: {code_final.name}")
            os.rename(code_tmp, code_final)
            _chmod_restrictive(code_final, is_dir=True)
            code_tmp = None

            remaining_exports = list(export_tmps)
            export_tmps = []
            for exp_tmp, exp_final in remaining_exports:
                _publish_new_file(exp_tmp, exp_final, label="memory export")

            manifest_path = layout["manifests"] / manifest_name
            manifest_sha_path = layout["manifests"] / manifest_sha_name
            _atomic_write_new_file(manifest_path, manifest_bytes)
            _atomic_write_new_file(
                manifest_sha_path,
                f"{manifest_sha}  {manifest_name}\n".encode("utf-8"),
            )

            _append_log_entry(
                layout["logs"],
                {
                    "timestamp_utc": finished_utc,
                    "run_id": run_id,
                    "status": "SUCCESS",
                    "manifest": f"manifests/{manifest_name}",
                    "manifest_sha256": manifest_sha,
                    "database": db_meta["relative_path"],
                    "code": code_meta["relative_path"],
                    "permanent_export": exports_meta["permanent"]["status"],
                    "temporary_export": exports_meta["temporary"]["status"],
                },
            )
            return {
                "ok": True,
                "status": "SUCCESS",
                "run_id": run_id,
                "timestamp_utc": finished_utc,
                "destination": str(resolved_dest),
                "manifest_path": str(manifest_path),
                "manifest_sha256": manifest_sha,
                "database": db_meta,
                "code": code_meta,
                "exports": exports_meta,
            }

    except BackupLockedError as lock_exc:
        _append_log_entry(
            layout["logs"],
            {
                "timestamp_utc": _utc_now_iso(),
                "status": "SKIPPED_LOCKED",
                "reason": str(lock_exc),
            },
        )
        return {
            "ok": False,
            "status": "SKIPPED_LOCKED",
            "error": str(lock_exc),
        }
    except Exception as exc:
        safe_err = _redact_log_text(f"{exc.__class__.__name__}: {exc}")
        with contextlib.suppress(Exception):
            _append_log_entry(
                layout["logs"],
                {
                    "timestamp_utc": _utc_now_iso(),
                    "status": "FAILED",
                    "error": safe_err,
                },
            )
        return {
            "ok": False,
            "status": "FAILED",
            "error": safe_err,
        }
    finally:
        if db_tmp is not None:
            with contextlib.suppress(OSError):
                db_tmp.unlink(missing_ok=True)
        if code_tmp is not None and code_tmp.exists():
            with contextlib.suppress(OSError):
                shutil.rmtree(code_tmp)
        for exp_tmp, _ in export_tmps:
            with contextlib.suppress(OSError):
                exp_tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Backup Verification (`backupcheck`)
# ---------------------------------------------------------------------------
def _parse_sha256_companion(sha_path: Path) -> str | None:
    try:
        content = sha_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not content:
        return None
    token = content.split()[0].strip().lower()
    if len(token) == 64 and all(ch in "0123456789abcdef" for ch in token):
        return token
    return None


def _inspect_recent_log_issues(logs_dir: Path, *, tail_lines: int = 20) -> list[str]:
    log_file = logs_dir / "backup.log"
    if not log_file.exists() or log_file.is_symlink():
        return []
    issues: list[str] = []
    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-tail_lines:]
    except OSError:
        return ["Could not read logs/backup.log."]
    for ln in lines:
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            continue
        status = str(rec.get("status", "")).upper()
        if status in {"FAILED", "SKIPPED_LOCKED", "MISSED"}:
            ts = rec.get("timestamp_utc", "unknown-time")
            detail = rec.get("error") or rec.get("reason") or status
            issues.append(f"[{ts}] {status}: {detail}")
    return issues


def run_backupcheck(
    *,
    dest_dir: str | Path | None = None,
    project_root: Path | None = None,
    db_path: Path | None = None,
    max_age_hours: float | None = None,
) -> dict[str, Any]:
    """Verify latest backup manifest, manifest hash, SQLite integrity, and code snapshot files."""
    resolved_project = (
        Path(project_root).resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[1]
    )
    missing: list[str] = []
    corrupt: list[str] = []
    mismatched: list[str] = []
    skipped: list[str] = []
    warnings: list[str] = []

    def _finish(ok: bool, summary_head: str, latest_manifest: str | None = None) -> dict[str, Any]:
        lines = [f"JARVIS Backup Check: {'PASS' if ok else 'FAIL'} — {summary_head}"]
        if latest_manifest:
            lines.append(f"Latest manifest: {latest_manifest}")
        if missing:
            lines.append("Missing:")
            lines.extend(f"  - {item}" for item in missing)
        if corrupt:
            lines.append("Corrupt:")
            lines.extend(f"  - {item}" for item in corrupt)
        if mismatched:
            lines.append("Mismatched:")
            lines.extend(f"  - {item}" for item in mismatched)
        if skipped:
            lines.append("Skipped / Failed Runs Logged:")
            lines.extend(f"  - {item}" for item in skipped)
        if warnings:
            lines.append("Warnings:")
            lines.extend(f"  - {item}" for item in warnings)
        lines.append(f"Note: {HASH_AUTHENTICITY_NOTE}")
        return {
            "ok": ok,
            "latest_manifest": latest_manifest,
            "missing": missing,
            "corrupt": corrupt,
            "mismatched": mismatched,
            "skipped": skipped,
            "warnings": warnings,
            "report": "\n".join(lines),
        }

    try:
        resolved_dest = resolve_and_validate_destination(
            dest_dir,
            project_root=resolved_project,
            db_path=db_path,
        )
    except BackupError as exc:
        missing.append(str(exc))
        return _finish(False, "Invalid or unset JARVIS_BACKUP_DIR.")

    if not resolved_dest.exists() or not resolved_dest.is_dir():
        missing.append(f"Backup destination folder does not exist: {resolved_dest}")
        return _finish(False, "Backup destination folder is missing.")

    for sub in BACKUP_SUBDIRS:
        sub_path = resolved_dest / sub
        if not sub_path.exists() or not sub_path.is_dir():
            missing.append(f"Required folder missing: {sub}/")
        elif sub_path.is_symlink():
            corrupt.append(f"Required folder is a symlink (unsafe): {sub}/")

    logs_dir = resolved_dest / "logs"
    if logs_dir.exists() and logs_dir.is_dir():
        skipped.extend(_inspect_recent_log_issues(logs_dir))

    manifests_dir = resolved_dest / "manifests"
    if not manifests_dir.exists() or not manifests_dir.is_dir():
        missing.append("No manifests/ directory found.")
        return _finish(False, "Manifests folder missing.")

    manifest_files = sorted(
        [
            p
            for p in manifests_dir.iterdir()
            if p.is_file() and not p.is_symlink() and p.name.startswith("manifest_") and p.suffix == ".json"
        ],
        key=lambda p: p.name,
    )
    if not manifest_files:
        missing.append("No backup manifest files found in manifests/.")
        return _finish(False, "No backup manifests found.")

    latest_manifest_path = manifest_files[-1]
    latest_sha_path = latest_manifest_path.with_suffix(".sha256")

    # 1. Verify manifest companion SHA-256 hash
    if not latest_sha_path.exists() or latest_sha_path.is_symlink():
        missing.append(f"Manifest hash file missing: manifests/{latest_sha_path.name}")
    else:
        expected_manifest_sha = _parse_sha256_companion(latest_sha_path)
        actual_manifest_sha = _sha256_file(latest_manifest_path)
        if expected_manifest_sha is None:
            corrupt.append(f"Malformed manifest hash file: manifests/{latest_sha_path.name}")
        elif actual_manifest_sha != expected_manifest_sha:
            mismatched.append(
                f"Manifest hash mismatch for manifests/{latest_manifest_path.name}: "
                f"expected {expected_manifest_sha}, got {actual_manifest_sha}"
            )

    # 2. Parse manifest JSON
    try:
        manifest = json.loads(latest_manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Manifest root is not a JSON object.")
    except Exception as exc:
        corrupt.append(f"Corrupt manifest JSON ({latest_manifest_path.name}): {exc}")
        return _finish(False, "Latest manifest is unreadable or corrupt.", latest_manifest_path.name)

    # Optional staleness / missed-run warning
    if max_age_hours is not None:
        ts_str = str(manifest.get("timestamp_utc") or "")
        try:
            snap_dt = datetime.strptime(ts_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            age_hours = (datetime.now(timezone.utc) - snap_dt).total_seconds() / 3600.0
            if age_hours > max_age_hours:
                warnings.append(
                    f"Latest backup is {age_hours:.1f}h old (exceeds {max_age_hours:.1f}h expected interval; "
                    "scheduled runs may have been missed while laptop was off/asleep/offline)."
                )
        except ValueError:
            corrupt.append(f"Invalid manifest timestamp_utc: {ts_str!r}")

    # 3. Verify database snapshot exists, hash matches, and SQLite PRAGMA integrity_check passes
    db_info = manifest.get("database")
    if not isinstance(db_info, dict) or not db_info.get("relative_path"):
        corrupt.append("Manifest is missing 'database' snapshot metadata.")
    else:
        db_rel = str(db_info["relative_path"])
        try:
            db_file = _check_path_within_root(
                resolved_dest / Path(*db_rel.split("/")),
                resolved_dest,
                label=f"database snapshot '{db_rel}'",
            )
        except BackupError as exc:
            corrupt.append(str(exc))
            db_file = None

        if db_file is not None:
            if not db_file.exists() or not db_file.is_file():
                missing.append(f"Database snapshot missing: {db_rel}")
            else:
                expected_db_sha = str(db_info.get("sha256") or "").lower()
                actual_db_sha = _sha256_file(db_file)
                if actual_db_sha != expected_db_sha:
                    mismatched.append(
                        f"Database snapshot hash mismatch ({db_rel}): "
                        f"expected {expected_db_sha}, got {actual_db_sha}"
                    )
                expected_db_size = db_info.get("size_bytes")
                actual_db_size = db_file.stat().st_size
                if expected_db_size is not None and int(expected_db_size) != actual_db_size:
                    mismatched.append(
                        f"Database snapshot size mismatch ({db_rel}): "
                        f"expected {expected_db_size}, got {actual_db_size}"
                    )
                try:
                    integrity_res, _, _ = _sqlite_integrity_and_schema(db_file)
                    if integrity_res != "ok":
                        corrupt.append(
                            f"Database snapshot failed SQLite PRAGMA integrity_check ({db_rel}): {integrity_res}"
                        )
                except sqlite3.Error as exc:
                    corrupt.append(f"Database snapshot is corrupt SQLite ({db_rel}): {exc}")

    # 4. Verify code snapshot directory and every per-file hash
    code_info = manifest.get("code")
    if not isinstance(code_info, dict) or not code_info.get("relative_path"):
        corrupt.append("Manifest is missing 'code' snapshot metadata.")
    else:
        code_rel = str(code_info["relative_path"])
        try:
            code_dir = _check_path_within_root(
                resolved_dest / Path(*code_rel.split("/")),
                resolved_dest,
                label=f"code snapshot '{code_rel}'",
            )
        except BackupError as exc:
            corrupt.append(str(exc))
            code_dir = None

        if code_dir is not None:
            if not code_dir.exists() or not code_dir.is_dir():
                missing.append(f"Code snapshot folder missing: {code_rel}")
            else:
                listed_files = code_info.get("files")
                if not isinstance(listed_files, list) or not listed_files:
                    corrupt.append("Manifest code.files list is missing or empty.")
                else:
                    expected_rels: set[str] = set()
                    for entry in listed_files:
                        rel_f = str(entry.get("relative_path", ""))
                        expected_sha = str(entry.get("sha256", "")).lower()
                        expected_rels.add(rel_f)
                        try:
                            f_path = _check_path_within_root(
                                code_dir / Path(*rel_f.split("/")),
                                code_dir,
                                label=f"code file '{rel_f}'",
                            )
                        except BackupError as exc:
                            corrupt.append(str(exc))
                            continue

                        if not f_path.exists() or not f_path.is_file():
                            missing.append(f"Code snapshot file missing: {code_rel}/{rel_f}")
                            continue
                        actual_sha = _sha256_file(f_path)
                        if actual_sha != expected_sha:
                            mismatched.append(
                                f"Code snapshot file hash mismatch ({code_rel}/{rel_f}): "
                                f"expected {expected_sha}, got {actual_sha}"
                            )

                    # Also flag any unexpected extra file added inside the code snapshot folder
                    for actual_p in sorted(p for p in code_dir.rglob("*") if p.is_file() or p.is_symlink()):
                        rel_actual = actual_p.relative_to(code_dir).as_posix()
                        if rel_actual not in expected_rels:
                            mismatched.append(
                                f"Unexpected extra file in code snapshot: {code_rel}/{rel_actual}"
                            )

    # 5. Verify redacted permanent/temporary text exports (when listed in manifest)
    exports_info = manifest.get("exports")
    if isinstance(exports_info, dict):
        for bucket in ("permanent", "temporary"):
            ex_meta = exports_info.get(bucket)
            if not isinstance(ex_meta, dict):
                continue
            if str(ex_meta.get("status", "")) == "skipped_redaction_uncertain":
                skipped.append(
                    f"Redacted {bucket} export skipped (redaction uncertain: {ex_meta.get('reason', 'unknown')})."
                )
                continue
            ex_rel = ex_meta.get("relative_path")
            if not ex_rel:
                continue
            try:
                ex_file = _check_path_within_root(
                    resolved_dest / Path(*str(ex_rel).split("/")),
                    resolved_dest,
                    label=f"{bucket} export '{ex_rel}'",
                )
            except BackupError as exc:
                corrupt.append(str(exc))
                continue
            if not ex_file.exists() or not ex_file.is_file():
                missing.append(f"Redacted {bucket} export missing: {ex_rel}")
            else:
                expected_ex_sha = str(ex_meta.get("sha256") or "").lower()
                actual_ex_sha = _sha256_file(ex_file)
                if actual_ex_sha != expected_ex_sha:
                    mismatched.append(
                        f"Redacted {bucket} export hash mismatch ({ex_rel}): "
                        f"expected {expected_ex_sha}, got {actual_ex_sha}"
                    )

    ok = not (missing or corrupt or mismatched)
    summary = (
        "Latest database snapshot, code snapshot, manifest hash, and SQLite integrity verified."
        if ok
        else "One or more backup verification checks failed (see details below)."
    )
    return _finish(ok, summary, latest_manifest_path.name)


# ---------------------------------------------------------------------------
# Retention Analysis & Storage Advisory (NEVER deletes automatically)
# ---------------------------------------------------------------------------
def _directory_size_bytes(root: Path) -> int:
    total = 0
    for p in root.rglob("*"):
        if p.is_file() and not p.is_symlink():
            with contextlib.suppress(OSError):
                total += p.stat().st_size
    return total


def analyze_retention(
    *,
    dest_dir: str | Path | None = None,
    project_root: Path | None = None,
    db_path: Path | None = None,
    now_utc: datetime | None = None,
    expected_interval_hours: float = 1.0,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    max_storage_bytes: int = DEFAULT_MAX_STORAGE_BYTES,
    disk_usage_fn: Any = shutil.disk_usage,
) -> dict[str, Any]:
    """Report hourly (24), daily (7), and weekly (4) snapshot counts, missed/duplicate runs, and storage advisory.

    Clear tier classification rule (UTC manifest timestamps, newest-first):
    - Hourly (target 24): newest snapshot per distinct UTC hour `YYYY-MM-DDTHH`.
    - Daily  (target 7):  newest snapshot per distinct UTC calendar day `YYYY-MM-DD`.
    - Weekly (target 4):  newest snapshot per distinct ISO UTC week `YYYY-Www`.
    NEVER deletes or prunes any file automatically; only proposes candidates if storage is large or disk is low.
    """
    resolved_project = (
        Path(project_root).resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[1]
    )
    resolved_dest = resolve_and_validate_destination(
        dest_dir,
        project_root=resolved_project,
        db_path=db_path,
    )
    now = now_utc or datetime.now(timezone.utc)

    manifests_dir = resolved_dest / "manifests"
    snapshots: list[dict[str, Any]] = []
    if manifests_dir.exists() and manifests_dir.is_dir():
        for mp in sorted(
            p
            for p in manifests_dir.iterdir()
            if p.is_file() and not p.is_symlink() and p.name.startswith("manifest_") and p.suffix == ".json"
        ):
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
                ts_str = str(data.get("timestamp_utc") or "")
                dt = datetime.strptime(ts_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            except Exception:
                continue
            snapshots.append(
                {
                    "run_id": str(data.get("run_id") or mp.stem),
                    "manifest_name": mp.name,
                    "timestamp_utc": ts_str,
                    "dt": dt,
                    "hour_key": dt.strftime("%Y-%m-%dT%H"),
                    "day_key": dt.strftime("%Y-%m-%d"),
                    "week_key": f"{dt.isocalendar().year}-W{dt.isocalendar().week:02d}",
                }
            )

    snapshots.sort(key=lambda s: (s["dt"], s["manifest_name"]))

    # Pick newest snapshot per distinct UTC hour, day, and ISO week
    hourly_map: dict[str, dict[str, Any]] = {}
    daily_map: dict[str, dict[str, Any]] = {}
    weekly_map: dict[str, dict[str, Any]] = {}
    hour_groups: dict[str, list[dict[str, Any]]] = {}

    for snap in snapshots:
        hourly_map[snap["hour_key"]] = snap
        daily_map[snap["day_key"]] = snap
        weekly_map[snap["week_key"]] = snap
        hour_groups.setdefault(snap["hour_key"], []).append(snap)

    hourly_keep = [
        hourly_map[k]["manifest_name"]
        for k in sorted(hourly_map.keys(), reverse=True)[:RETENTION_HOURLY_TARGET]
    ]
    daily_keep = [
        daily_map[k]["manifest_name"]
        for k in sorted(daily_map.keys(), reverse=True)[:RETENTION_DAILY_TARGET]
    ]
    weekly_keep = [
        weekly_map[k]["manifest_name"]
        for k in sorted(weekly_map.keys(), reverse=True)[:RETENTION_WEEKLY_TARGET]
    ]
    keep_union = set(hourly_keep) | set(daily_keep) | set(weekly_keep)

    # Detect duplicate runs (more than one snapshot within the same UTC hour)
    duplicate_runs: list[dict[str, Any]] = []
    for hkey, grp in sorted(hour_groups.items()):
        if len(grp) > 1:
            duplicate_runs.append(
                {
                    "hour_utc": hkey,
                    "count": len(grp),
                    "manifests": [g["manifest_name"] for g in grp],
                }
            )

    # Detect missed runs (gaps > 1.5 * expected_interval_hours, or staleness > 2 * expected_interval_hours)
    missed_runs: list[str] = []
    gap_threshold_sec = expected_interval_hours * 3600.0 * 1.5
    for prev_s, cur_s in zip(snapshots, snapshots[1:], strict=False):
        delta_sec = (cur_s["dt"] - prev_s["dt"]).total_seconds()
        if delta_sec > gap_threshold_sec:
            missed_runs.append(
                f"Gap of {delta_sec / 3600.0:.1f}h between {prev_s['timestamp_utc']} and {cur_s['timestamp_utc']}"
            )
    if snapshots:
        latest_age_sec = (now - snapshots[-1]["dt"]).total_seconds()
        if latest_age_sec > expected_interval_hours * 3600.0 * 2.0:
            missed_runs.append(
                f"Latest snapshot ({snapshots[-1]['timestamp_utc']}) is {latest_age_sec / 3600.0:.1f}h old "
                f"(exceeds {expected_interval_hours * 2.0:.1f}h expected window)."
            )
    else:
        missed_runs.append("No backup manifests found yet.")

    # Storage size & free disk space inspection (advisory only — NEVER prunes automatically)
    total_backup_bytes = _directory_size_bytes(resolved_dest) if resolved_dest.exists() else 0
    free_bytes = 0
    low_disk = False
    try:
        du = disk_usage_fn(resolved_dest if resolved_dest.exists() else resolved_dest.parent)
        free_bytes = int(du.free) if hasattr(du, "free") else int(du[2])
        low_disk = free_bytes < min_free_bytes
    except OSError:
        low_disk = True

    storage_large = total_backup_bytes > max_storage_bytes
    proposed_manual_removals: list[dict[str, Any]] = []
    if storage_large or low_disk:
        for snap in snapshots:
            if snap["manifest_name"] not in keep_union:
                reason = (
                    "duplicate within same UTC hour"
                    if len(hour_groups.get(snap["hour_key"], [])) > 1
                    and hourly_map[snap["hour_key"]]["manifest_name"] != snap["manifest_name"]
                    else "outside 24 hourly / 7 daily / 4 weekly retention representatives"
                )
                proposed_manual_removals.append(
                    {
                        "manifest": snap["manifest_name"],
                        "timestamp_utc": snap["timestamp_utc"],
                        "reason": reason,
                    }
                )

    lines = [
        "JARVIS Backup Retention Report (READ-ONLY — zero automatic deletion):",
        f"  Total snapshots: {len(snapshots)}",
        f"  Hourly (newest per distinct UTC hour): {len(hourly_keep)}/{RETENTION_HOURLY_TARGET} (distinct hours={len(hourly_map)})",
        f"  Daily  (newest per distinct UTC day):  {len(daily_keep)}/{RETENTION_DAILY_TARGET} (distinct days={len(daily_map)})",
        f"  Weekly (newest per distinct ISO week): {len(weekly_keep)}/{RETENTION_WEEKLY_TARGET} (distinct weeks={len(weekly_map)})",
        f"  Storage used: {total_backup_bytes} bytes (advisory limit: {max_storage_bytes} bytes)",
        f"  Disk free:    {free_bytes} bytes (low-disk threshold: {min_free_bytes} bytes)",
    ]
    if low_disk:
        lines.append("  WARNING: Low disk space detected! Review proposed manual removals or free disk space.")
    if storage_large:
        lines.append("  WARNING: Backup storage exceeds advisory threshold. Waiting for your manual approval.")
    if missed_runs:
        lines.append("  Missed / Stale Runs:")
        lines.extend(f"    - {m}" for m in missed_runs)
    if duplicate_runs:
        lines.append("  Duplicate Runs (multiple snapshots in same UTC hour):")
        lines.extend(f"    - {d['hour_utc']}: {d['count']} snapshots" for d in duplicate_runs)
    if proposed_manual_removals:
        lines.append("  Proposed Manual Removals (NOT deleted — awaiting your explicit approval):")
        for cand in proposed_manual_removals:
            lines.append(f"    - {cand['manifest']} ({cand['timestamp_utc']}): {cand['reason']}")

    return {
        "total_snapshots": len(snapshots),
        "hourly_count": len(hourly_keep),
        "hourly_target": RETENTION_HOURLY_TARGET,
        "daily_count": len(daily_keep),
        "daily_target": RETENTION_DAILY_TARGET,
        "weekly_count": len(weekly_keep),
        "weekly_target": RETENTION_WEEKLY_TARGET,
        "missed_runs": missed_runs,
        "duplicate_runs": duplicate_runs,
        "total_backup_bytes": total_backup_bytes,
        "free_bytes": free_bytes,
        "low_disk": low_disk,
        "storage_large": storage_large,
        "proposed_manual_removals": proposed_manual_removals,
        "report": "\n".join(lines),
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Standalone offline JARVIS backup & verification utility (uses JARVIS_BACKUP_DIR)."
    )
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Create a verified database + source code + redacted export backup.")
    run_p.add_argument("--dest", default=None, help="Override JARVIS_BACKUP_DIR destination folder.")
    run_p.add_argument("--project-root", default=None, help="Override JARVIS project root.")
    run_p.add_argument("--db", default=None, help="Override source SQLite database path.")

    chk_p = sub.add_parser("backupcheck", help="Verify the latest backup manifest, hashes, and SQLite integrity.")
    chk_p.add_argument("--dest", default=None, help="Override JARVIS_BACKUP_DIR destination folder.")
    chk_p.add_argument("--project-root", default=None, help="Override JARVIS project root.")
    chk_p.add_argument("--db", default=None, help="Optional live database path to validate separation.")
    chk_p.add_argument(
        "--max-age-hours",
        type=float,
        default=None,
        help="Warn if latest backup is older than this many hours.",
    )

    ret_p = sub.add_parser("retention", help="Report hourly/daily/weekly snapshot counts and storage advisory.")
    ret_p.add_argument("--dest", default=None, help="Override JARVIS_BACKUP_DIR destination folder.")
    ret_p.add_argument("--project-root", default=None, help="Override JARVIS project root.")
    ret_p.add_argument("--db", default=None, help="Optional live database path to validate separation.")

    args = parser.parse_args(argv)
    cmd = args.command or "run"

    if cmd == "backupcheck":
        res = run_backupcheck(
            dest_dir=getattr(args, "dest", None),
            project_root=Path(args.project_root) if getattr(args, "project_root", None) else None,
            db_path=Path(args.db) if getattr(args, "db", None) else None,
            max_age_hours=getattr(args, "max_age_hours", None),
        )
        print(res["report"])
        return 0 if res["ok"] else 1

    if cmd == "retention":
        try:
            rep = analyze_retention(
                dest_dir=getattr(args, "dest", None),
                project_root=Path(args.project_root) if getattr(args, "project_root", None) else None,
                db_path=Path(args.db) if getattr(args, "db", None) else None,
            )
            print(rep["report"])
            return 0
        except BackupError as exc:
            print(f"JARVIS Retention Report FAILED: {exc}", file=sys.stderr)
            return 1

    res = run_backup(
        project_root=Path(args.project_root) if getattr(args, "project_root", None) else None,
        dest_dir=getattr(args, "dest", None),
        db_path=Path(args.db) if getattr(args, "db", None) else None,
    )
    if res["ok"]:
        print(
            f"JARVIS Backup SUCCESS ({res['run_id']}): "
            f"db={res['database']['relative_path']} | code={res['code']['relative_path']} "
            f"| manifest={Path(res['manifest_path']).name}"
        )
        return 0
    if res.get("status") == "SKIPPED_LOCKED":
        print(f"JARVIS Backup SKIPPED (concurrent run locked): {res.get('error')}")
        return 2
    print(f"JARVIS Backup FAILED: {res.get('error')}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
