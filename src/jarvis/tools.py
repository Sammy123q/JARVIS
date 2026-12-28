"""Local automation tools and Gemini Interactions API function registry for JARVIS."""

from __future__ import annotations

import ast
import fnmatch
import math
import operator
import os
import platform
import re
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, cast

from jarvis.memory import MemoryStore

_ALLOWED_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_factorial(n: float) -> int:
    if isinstance(n, bool) or not float(n).is_integer():
        raise ValueError("factorial() requires an integer.")
    val = int(n)
    if val < 0 or val > 1000:
        raise ValueError("factorial() input must be between 0 and 1000.")
    return math.factorial(val)


_ALLOWED_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "pow": math.pow,
    "factorial": _safe_factorial,
}

_ALLOWED_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def safe_calculate(expression: str) -> int | float:
    """Safely evaluate a mathematical expression using Python's AST (no eval)."""
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Empty expression.")
    if len(cleaned) > 256:
        raise ValueError("Expression is too long (max 256 characters).")

    # Support natural percentage expressions such as "15% of 240".
    cleaned = re.sub(
        r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)",
        r"((\1 / 100) * \2)",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = cleaned.replace("^", "**")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical expression: {expression!r}") from exc

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return node.value
            raise ValueError("Only numeric literals are allowed.")
        if isinstance(node, ast.Name):
            name = node.id.lower()
            if name in _ALLOWED_CONSTANTS:
                return _ALLOWED_CONSTANTS[name]
            raise ValueError(f"Unknown identifier: {node.id!r}")
        if isinstance(node, ast.UnaryOp):
            op = _ALLOWED_UNARYOPS.get(type(node.op))
            if op is None:
                raise ValueError("Unsupported unary operator.")
            return op(_eval(node.operand))
        if isinstance(node, ast.BinOp):
            op = _ALLOWED_BINOPS.get(type(node.op))
            if op is None:
                raise ValueError("Unsupported binary operator.")
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent magnitude exceeds safe limit (1000).")
            return op(left, right)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct math function calls are allowed.")
            fn_name = node.func.id.lower()
            fn = _ALLOWED_FUNCS.get(fn_name)
            if fn is None:
                raise ValueError(f"Unsupported function: {node.func.id!r}")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported in calculations.")
            args = [_eval(arg) for arg in node.args]
            return fn(*args)
        raise ValueError(f"Unsupported syntax element: {type(node).__name__}")

    result = _eval(tree)
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return round(result, 10) if isinstance(result, float) else result


def _read_linux_memory_mb() -> dict[str, float] | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    values: dict[str, int] = {}
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) != 2:
                continue
            key = parts[0].strip()
            amount = parts[1].strip().split()[0]
            if amount.isdigit():
                values[key] = int(amount)
    except OSError:
        return None

    total_kb = values.get("MemTotal")
    avail_kb = values.get("MemAvailable", values.get("MemFree"))
    if not total_kb or avail_kb is None:
        return None
    used_kb = max(0, total_kb - avail_kb)
    return {
        "total_mb": round(total_kb / 1024, 1),
        "used_mb": round(used_kb / 1024, 1),
        "available_mb": round(avail_kb / 1024, 1),
        "percent_used": round((used_kb / total_kb) * 100, 1),
    }


def _read_load_average() -> list[float] | None:
    getloadavg = cast(
        Callable[[], tuple[float, ...]] | None,
        getattr(os, "getloadavg", None),
    )
    if not callable(getloadavg):
        return None
    try:
        return [round(value, 2) for value in getloadavg()]
    except OSError:
        return None


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., dict[str, Any]]

    def to_gemini_declaration(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """Registers and executes JARVIS automation tools safely."""

    def __init__(
        self,
        *,
        memory: MemoryStore,
        workspace_dir: Path,
        on_timer_complete: Callable[[str, int], None] | None = None,
    ) -> None:
        self.memory = memory
        self.workspace_dir = Path(workspace_dir).resolve()
        self.on_timer_complete = on_timer_complete
        self._timers: list[threading.Timer] = []
        self._tools: dict[str, ToolSpec] = {}
        self._register_builtin_tools()

    def _resolve_workspace_path(self, relative_path: str = ".") -> Path:
        candidate = (self.workspace_dir / relative_path).resolve()
        try:
            candidate.relative_to(self.workspace_dir)
        except ValueError as exc:
            raise ValueError(
                f"Access denied: path '{relative_path}' escapes workspace '{self.workspace_dir}'."
            ) from exc
        return candidate

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def declarations(self) -> list[dict[str, Any]]:
        return [spec.to_gemini_declaration() for spec in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        args = arguments or {}
        try:
            return spec.handler(**args)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def cancel_timers(self) -> None:
        for timer in self._timers:
            timer.cancel()
        self._timers.clear()

    def _register_builtin_tools(self) -> None:
        self.register(
            ToolSpec(
                name="get_current_time",
                description="Get the current local date, time, day of week, and timezone.",
                parameters={"type": "object", "properties": {}},
                handler=self._tool_get_current_time,
            )
        )
        self.register(
            ToolSpec(
                name="calculate",
                description=(
                    "Safely evaluate a mathematical expression (arithmetic, powers, "
                    "percentages like '15% of 240', sqrt, sin, cos, log, pi, factorial)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Math expression to evaluate, e.g. '25 * 48 + sqrt(144)'.",
                        }
                    },
                    "required": ["expression"],
                },
                handler=self._tool_calculate,
            )
        )
        self.register(
            ToolSpec(
                name="get_system_status",
                description="Inspect system diagnostics including OS, CPU cores, load, memory, disk usage, and JARVIS stats.",
                parameters={"type": "object", "properties": {}},
                handler=self._tool_get_system_status,
            )
        )
        self.register(
            ToolSpec(
                name="add_note",
                description="Save a persistent note to JARVIS memory.",
                parameters={
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "Text of the note to store."},
                        "tag": {
                            "type": "string",
                            "description": "Optional category tag (default: 'general').",
                        },
                    },
                    "required": ["content"],
                },
                handler=self._tool_add_note,
            )
        )
        self.register(
            ToolSpec(
                name="list_notes",
                description="List saved notes from JARVIS memory, optionally filtered by tag.",
                parameters={
                    "type": "object",
                    "properties": {
                        "tag": {"type": "string", "description": "Optional tag filter."},
                        "limit": {"type": "integer", "description": "Max notes to return (default 20)."},
                    },
                },
                handler=self._tool_list_notes,
            )
        )
        self.register(
            ToolSpec(
                name="search_notes",
                description="Search saved notes by keyword.",
                parameters={
                    "type": "object",
                    "properties": {
                        "keyword": {"type": "string", "description": "Keyword to search in notes."}
                    },
                    "required": ["keyword"],
                },
                handler=self._tool_search_notes,
            )
        )
        self.register(
            ToolSpec(
                name="delete_note",
                description="Delete a saved note by its numeric ID.",
                parameters={
                    "type": "object",
                    "properties": {
                        "note_id": {"type": "integer", "description": "ID of the note to delete."}
                    },
                    "required": ["note_id"],
                },
                handler=self._tool_delete_note,
            )
        )
        self.register(
            ToolSpec(
                name="add_task",
                description="Add a new task or reminder to the persistent task list.",
                parameters={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Task description."},
                        "priority": {
                            "type": "string",
                            "enum": ["low", "normal", "high"],
                            "description": "Task priority level.",
                        },
                    },
                    "required": ["title"],
                },
                handler=self._tool_add_task,
            )
        )
        self.register(
            ToolSpec(
                name="list_tasks",
                description="List tasks in the persistent task list.",
                parameters={
                    "type": "object",
                    "properties": {
                        "include_done": {
                            "type": "boolean",
                            "description": "Whether to include completed tasks (default true).",
                        }
                    },
                },
                handler=self._tool_list_tasks,
            )
        )
        self.register(
            ToolSpec(
                name="complete_task",
                description="Mark a task as completed by its numeric ID.",
                parameters={
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "integer", "description": "ID of the task to complete."}
                    },
                    "required": ["task_id"],
                },
                handler=self._tool_complete_task,
            )
        )
        self.register(
            ToolSpec(
                name="delete_task",
                description="Delete a task by its numeric ID.",
                parameters={
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "integer", "description": "ID of the task to delete."}
                    },
                    "required": ["task_id"],
                },
                handler=self._tool_delete_task,
            )
        )
        self.register(
            ToolSpec(
                name="list_files",
                description="List files and directories inside the current workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative directory path inside workspace (default '.').",
                        },
                        "pattern": {
                            "type": "string",
                            "description": "Optional glob pattern like '*.py'.",
                        },
                    },
                },
                handler=self._tool_list_files,
            )
        )
        self.register(
            ToolSpec(
                name="search_files",
                description="Search workspace filenames matching a glob or substring pattern.",
                parameters={
                    "type": "object",
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "Glob or filename substring, e.g. '*.py' or 'config'.",
                        },
                        "path": {
                            "type": "string",
                            "description": "Relative base directory (default '.').",
                        },
                    },
                    "required": ["pattern"],
                },
                handler=self._tool_search_files,
            )
        )
        self.register(
            ToolSpec(
                name="read_file_snippet",
                description="Read the first lines of a text file inside the workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path in workspace."},
                        "max_lines": {
                            "type": "integer",
                            "description": "Maximum lines to read (default 40, max 200).",
                        },
                    },
                    "required": ["path"],
                },
                handler=self._tool_read_file_snippet,
            )
        )
        self.register(
            ToolSpec(
                name="set_timer",
                description="Start a non-blocking countdown timer in seconds with an optional label.",
                parameters={
                    "type": "object",
                    "properties": {
                        "seconds": {
                            "type": "integer",
                            "description": "Countdown duration in seconds (1 to 86400).",
                        },
                        "label": {
                            "type": "string",
                            "description": "Optional reminder label for when the timer finishes.",
                        },
                    },
                    "required": ["seconds"],
                },
                handler=self._tool_set_timer,
            )
        )

    # --- Tool Implementations ---

    def _tool_get_current_time(self) -> dict[str, Any]:
        now = datetime.now().astimezone()
        return {
            "ok": True,
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%I:%M:%S %p"),
            "time_24h": now.strftime("%H:%M:%S"),
            "weekday": now.strftime("%A"),
            "timezone": now.tzname() or "local",
            "iso": now.isoformat(timespec="seconds"),
        }

    def _tool_calculate(self, expression: str) -> dict[str, Any]:
        value = safe_calculate(expression)
        return {"ok": True, "expression": expression, "result": value}

    def _tool_get_system_status(self) -> dict[str, Any]:
        disk = shutil.disk_usage(self.workspace_dir)
        return {
            "ok": True,
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count() or 1,
            "load_average_1m_5m_15m": _read_load_average(),
            "memory": _read_linux_memory_mb(),
            "disk": {
                "total_gb": round(disk.total / (1024**3), 2),
                "used_gb": round(disk.used / (1024**3), 2),
                "free_gb": round(disk.free / (1024**3), 2),
                "percent_used": round((disk.used / disk.total) * 100, 1) if disk.total else 0.0,
            },
            "workspace": str(self.workspace_dir),
            "jarvis_memory": self.memory.stats(),
        }

    def _tool_add_note(self, content: str, tag: str = "general") -> dict[str, Any]:
        note = self.memory.add_note(content, tag=tag)
        return {"ok": True, "note": note.to_dict()}

    def _tool_list_notes(self, tag: str | None = None, limit: int = 20) -> dict[str, Any]:
        notes = self.memory.list_notes(tag=tag, limit=int(limit))
        return {"ok": True, "count": len(notes), "notes": [n.to_dict() for n in notes]}

    def _tool_search_notes(self, keyword: str) -> dict[str, Any]:
        notes = self.memory.search_notes(keyword)
        return {"ok": True, "keyword": keyword, "count": len(notes), "notes": [n.to_dict() for n in notes]}

    def _tool_delete_note(self, note_id: int) -> dict[str, Any]:
        deleted = self.memory.delete_note(int(note_id))
        return {"ok": deleted, "note_id": int(note_id), "deleted": deleted}

    def _tool_add_task(self, title: str, priority: str = "normal") -> dict[str, Any]:
        task = self.memory.add_task(title, priority=priority)
        return {"ok": True, "task": task.to_dict()}

    def _tool_list_tasks(self, include_done: bool = True) -> dict[str, Any]:
        tasks = self.memory.list_tasks(include_done=bool(include_done))
        return {"ok": True, "count": len(tasks), "tasks": [t.to_dict() for t in tasks]}

    def _tool_complete_task(self, task_id: int) -> dict[str, Any]:
        task = self.memory.complete_task(int(task_id))
        if task is None:
            return {"ok": False, "error": f"Task #{task_id} not found."}
        return {"ok": True, "task": task.to_dict()}

    def _tool_delete_task(self, task_id: int) -> dict[str, Any]:
        deleted = self.memory.delete_task(int(task_id))
        return {"ok": deleted, "task_id": int(task_id), "deleted": deleted}

    def _tool_list_files(self, path: str = ".", pattern: str = "*") -> dict[str, Any]:
        target = self._resolve_workspace_path(path)
        if not target.exists():
            return {"ok": False, "error": f"Directory not found: {path}"}
        if not target.is_dir():
            return {"ok": False, "error": f"Not a directory: {path}"}

        entries = []
        for entry in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if entry.name.startswith(".") and pattern == "*":
                continue
            if not fnmatch.fnmatch(entry.name, pattern):
                continue
            entries.append(
                {
                    "name": entry.name,
                    "type": "dir" if entry.is_dir() else "file",
                    "size_bytes": entry.stat().st_size if entry.is_file() else None,
                }
            )
            if len(entries) >= 100:
                break
        return {
            "ok": True,
            "path": str(target.relative_to(self.workspace_dir)),
            "count": len(entries),
            "entries": entries,
        }

    def _tool_search_files(self, pattern: str, path: str = ".") -> dict[str, Any]:
        base = self._resolve_workspace_path(path)
        if not base.exists() or not base.is_dir():
            return {"ok": False, "error": f"Directory not found: {path}"}
        glob = pattern if any(ch in pattern for ch in "*?[]") else f"*{pattern}*"
        matches: list[str] = []
        for root, dirs, files in os.walk(base):
            dirs[:] = [
                d for d in dirs if not d.startswith(".") and d not in {"__pycache__", "node_modules", ".venv"}
            ]
            for filename in sorted(files):
                if fnmatch.fnmatch(filename.lower(), glob.lower()):
                    rel = (Path(root) / filename).relative_to(self.workspace_dir)
                    matches.append(str(rel))
                    if len(matches) >= 50:
                        return {"ok": True, "pattern": pattern, "count": len(matches), "matches": matches}
        return {"ok": True, "pattern": pattern, "count": len(matches), "matches": matches}

    def _tool_read_file_snippet(self, path: str, max_lines: int = 40) -> dict[str, Any]:
        target = self._resolve_workspace_path(path)
        if not target.exists() or not target.is_file():
            return {"ok": False, "error": f"File not found: {path}"}
        limit = max(1, min(int(max_lines), 200))
        lines: list[str] = []
        with target.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                if idx >= limit:
                    break
                lines.append(line.rstrip("\n"))
        return {
            "ok": True,
            "path": str(target.relative_to(self.workspace_dir)),
            "lines_returned": len(lines),
            "content": "\n".join(lines),
        }

    def _tool_set_timer(self, seconds: int, label: str = "Timer") -> dict[str, Any]:
        secs = int(seconds)
        if secs < 1 or secs > 86400:
            return {"ok": False, "error": "Timer duration must be between 1 and 86400 seconds."}
        clean_label = (label or "Timer").strip() or "Timer"

        def _fire() -> None:
            if self.on_timer_complete is not None:
                self.on_timer_complete(clean_label, secs)

        timer = threading.Timer(secs, _fire)
        timer.daemon = True
        timer.start()
        self._timers.append(timer)
        return {"ok": True, "seconds": secs, "label": clean_label}
