"""Persistent SQLite storage for JARVIS notes, tasks, and chat history."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jarvis.brain import redact


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _inserted_id(cursor: sqlite3.Cursor) -> int:
    if cursor.lastrowid is None:
        raise RuntimeError("SQLite did not return an ID for the inserted row.")
    return cursor.lastrowid


@dataclass(slots=True)
class Note:
    id: int
    content: str
    tag: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "tag": self.tag,
            "created_at": self.created_at,
        }


@dataclass(slots=True)
class Task:
    id: int
    title: str
    done: bool
    priority: str
    created_at: str
    completed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "done": self.done,
            "priority": self.priority,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
        }


@dataclass(slots=True)
class HistoryEntry:
    id: int
    role: str
    content: str
    engine: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "content": self.content,
            "engine": self.engine,
            "created_at": self.created_at,
        }


class MemoryStore:
    """Thread-safe local SQLite persistence for JARVIS."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield a connection that commits/rolls back AND is always closed.

        ``with sqlite3.connect(...)`` alone only commits; it leaves the file handle open,
        which keeps the database locked on Windows until garbage collection.
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:  # commit / rollback
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    tag TEXT NOT NULL DEFAULT 'general',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0,
                    priority TEXT NOT NULL DEFAULT 'normal',
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    engine TEXT NOT NULL DEFAULT 'local',
                    created_at TEXT NOT NULL
                );
                """
            )

    # --- Notes ---

    def add_note(self, content: str, tag: str = "general") -> Note:
        cleaned = redact(content.strip())
        if not cleaned:
            raise ValueError("Note content cannot be empty.")
        clean_tag = redact((tag or "general").strip().lower()) or "general"
        created_at = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO notes (content, tag, created_at) VALUES (?, ?, ?)",
                (cleaned, clean_tag, created_at),
            )
            note_id = _inserted_id(cur)
        return Note(id=note_id, content=cleaned, tag=clean_tag, created_at=created_at)

    def list_notes(self, *, tag: str | None = None, limit: int = 50) -> list[Note]:
        query = "SELECT id, content, tag, created_at FROM notes"
        params: list[Any] = []
        if tag:
            query += " WHERE LOWER(tag) = LOWER(?)"
            params.append(tag.strip())
        query += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, limit))
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            Note(
                id=row["id"],
                content=row["content"],
                tag=row["tag"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def search_notes(self, keyword: str, limit: int = 20) -> list[Note]:
        # Treat the keyword literally: escape LIKE wildcards using '!' as the escape char.
        escaped = keyword.strip().replace("!", "!!").replace("%", "!%").replace("_", "!_")
        term = f"%{escaped}%"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, content, tag, created_at
                FROM notes
                WHERE content LIKE ? ESCAPE '!' OR tag LIKE ? ESCAPE '!'
                ORDER BY id DESC
                LIMIT ?
                """,
                (term, term, max(1, limit)),
            ).fetchall()
        return [
            Note(
                id=row["id"],
                content=row["content"],
                tag=row["tag"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def delete_note(self, note_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            return cur.rowcount > 0

    # --- Tasks ---

    def add_task(self, title: str, priority: str = "normal") -> Task:
        cleaned = redact(title.strip())
        if not cleaned:
            raise ValueError("Task title cannot be empty.")
        clean_priority = (priority or "normal").strip().lower()
        if clean_priority not in {"low", "normal", "high"}:
            clean_priority = "normal"
        created_at = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO tasks (title, done, priority, created_at) VALUES (?, 0, ?, ?)",
                (cleaned, clean_priority, created_at),
            )
            task_id = _inserted_id(cur)
        return Task(
            id=task_id,
            title=cleaned,
            done=False,
            priority=clean_priority,
            created_at=created_at,
            completed_at=None,
        )

    def list_tasks(self, *, include_done: bool = True, limit: int = 50) -> list[Task]:
        query = "SELECT id, title, done, priority, created_at, completed_at FROM tasks"
        params: list[Any] = []
        if not include_done:
            query += " WHERE done = 0"
        query += " ORDER BY done ASC, id DESC LIMIT ?"
        params.append(max(1, limit))
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            Task(
                id=row["id"],
                title=row["title"],
                done=bool(row["done"]),
                priority=row["priority"],
                created_at=row["created_at"],
                completed_at=row["completed_at"],
            )
            for row in rows
        ]

    def complete_task(self, task_id: int) -> Task | None:
        completed_at = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE tasks SET done = 1, completed_at = ? WHERE id = ?",
                (completed_at, task_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT id, title, done, priority, created_at, completed_at FROM tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
        return Task(
            id=row["id"],
            title=row["title"],
            done=bool(row["done"]),
            priority=row["priority"],
            created_at=row["created_at"],
            completed_at=row["completed_at"],
        )

    def delete_task(self, task_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            return cur.rowcount > 0

    # --- Conversation History ---

    def add_history(self, role: str, content: str, engine: str = "local") -> HistoryEntry:
        created_at = _utc_now()
        safe_content = redact(content)
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO history (role, content, engine, created_at) VALUES (?, ?, ?, ?)",
                (role, safe_content, engine, created_at),
            )
            entry_id = _inserted_id(cur)
        return HistoryEntry(
            id=entry_id,
            role=role,
            content=safe_content,
            engine=engine,
            created_at=created_at,
        )

    def list_history(self, limit: int = 20) -> list[HistoryEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, engine, created_at
                FROM history
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        entries = [
            HistoryEntry(
                id=row["id"],
                role=row["role"],
                content=row["content"],
                engine=row["engine"],
                created_at=row["created_at"],
            )
            for row in rows
        ]
        entries.reverse()
        return entries

    def clear_history(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM history")
            return cur.rowcount

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            notes_count = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
            open_tasks = conn.execute("SELECT COUNT(*) FROM tasks WHERE done = 0").fetchone()[0]
            done_tasks = conn.execute("SELECT COUNT(*) FROM tasks WHERE done = 1").fetchone()[0]
            history_count = conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]
        return {
            "notes": int(notes_count),
            "open_tasks": int(open_tasks),
            "completed_tasks": int(done_tasks),
            "history_messages": int(history_count),
        }
