"""AI engine (Gemini Interactions API) and intelligent offline local fallback for JARVIS."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable
import time

from pathlib import Path
from jarvis.brain import (
    HISTORY_DISPLAY_LIMIT,
    LOCAL_FALLBACK_ENTRY,
    REPAIRS_LOG_LIMIT,
    ROUTES as BRAIN_ROUTES,
    RETRY_DELAY_SECONDS,
    ask_with_fallback,
    classify_exchange as brain_classify_exchange,
    cleanup_delete_exchange as brain_cleanup_delete_exchange,
    cleanup_dry_run as brain_cleanup_dry_run,
    cleanup_purge_quarantined as brain_cleanup_purge_quarantined,
    clear_memory as brain_clear_memory,
    debate_command as brain_debate_command,
    format_history as brain_format_history,
    format_latest_report_path as brain_format_latest_report_path,
    format_repairs as brain_format_repairs,
    format_usage as brain_format_usage,
    keep_conversation_permanent as brain_keep_conversation_permanent,
    notify as brain_notify,
    redact as brain_redact,
    restore_quarantined_item as brain_restore_quarantined_item,
    rollback_latest_backup as brain_rollback_latest_backup,
    route_question,
    run_backupcheck as brain_run_backupcheck,
    run_selfcheck as brain_run_selfcheck,
    search_web as brain_search_web,
    self_repair as brain_self_repair,
    set_lockdown as brain_set_lockdown,
    summarize_memory as brain_summarize_memory,
)
from jarvis.config import DEFAULT_MODEL, JarvisConfig
from jarvis.memory import MemoryStore
from jarvis.tools import ToolRegistry


@dataclass(slots=True)
class AssistantResponse:
    """Structured response produced by JARVIS for a user prompt."""

    text: str
    engine: str  # "gemini" or "local"
    model: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "engine": self.engine,
            "model": self.model,
            "tool_calls": self.tool_calls,
            "fallback_reason": self.fallback_reason,
        }


class GeminiEngine:
    """Gemini Interactions API client delegating to brain.py's routed fallback system."""

    def __init__(
        self,
        config: JarvisConfig,
        tools: ToolRegistry,
        *,
        client: Any | None = None,
        retry_delay: float = RETRY_DELAY_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
        brain_db_path: Path | None = None,
    ) -> None:
        self.config = config
        self.tools = tools
        self._client = client
        self.retry_delay = retry_delay
        self.sleep_fn = sleep_fn
        self.brain_db_path = brain_db_path
        self.previous_interaction_id: str | None = None

    def _ordered_models(self, prompt: str) -> list[str] | None:
        """Let brain.py's router pick the model chain unless a custom model was requested."""
        if self.config.model == DEFAULT_MODEL:
            return None
        route = route_question(prompt)
        chain: list[str] = []
        for name in [self.config.model, *BRAIN_ROUTES[route]]:
            if name and name not in chain:
                chain.append(name)
        return chain

    def reset(self) -> None:
        """Start a fresh server-side conversation thread."""
        self.previous_interaction_id = None

    def ask(self, prompt: str, *, announce: bool = True) -> AssistantResponse:
        result = ask_with_fallback(
            prompt,
            models=self._ordered_models(prompt),
            system_instruction=self.config.system_instruction,
            tools=self.tools.declarations(),
            tool_executor=self.tools.execute,
            previous_interaction_id=self.previous_interaction_id,
            client=self._client,
            retry_delay=self.retry_delay,
            sleep_fn=self.sleep_fn,
            announce=announce,
            db_path=self.brain_db_path,
        )

        if result["model"] == LOCAL_FALLBACK_ENTRY:
            return AssistantResponse(
                text=result["text"],
                engine="local",
                model=LOCAL_FALLBACK_ENTRY,
                tool_calls=[],
                fallback_reason="; ".join(result["errors"]) or "All Gemini models failed.",
            )

        if result["interaction_id"]:
            self.previous_interaction_id = result["interaction_id"]

        return AssistantResponse(
            text=result["text"],
            engine="gemini",
            model=result["model"],
            tool_calls=result["tool_calls"],
        )


class LocalFallbackEngine:
    """Offline natural-language intent router & command processor for JARVIS."""

    def __init__(self, config: JarvisConfig, tools: ToolRegistry) -> None:
        self.config = config
        self.tools = tools

    def ask(self, prompt: str) -> AssistantResponse:
        raw = prompt.strip()
        lower = raw.lower()
        user = self.config.user_name

        if not raw:
            return AssistantResponse(text=f"Standing by, {user}.", engine="local")

        # 1. Greetings & identity
        if re.fullmatch(r"(hi|hello|hey|yo|good\s+(morning|afternoon|evening))(\s+jarvis)?[!.\s]*", lower):
            return AssistantResponse(
                text=f"Good to see you, {user}. All local subsystems are online. How may I assist you?",
                engine="local",
            )
        if any(phrase in lower for phrase in ("who are you", "what are you", "introduce yourself")):
            return AssistantResponse(
                text=(
                    f"I am J.A.R.V.I.S. — Just A Rather Very Intelligent System, {user}. "
                    "I manage your tasks, notes, timers, calculations, system diagnostics, "
                    "workspace files, and Gemini-powered AI chat."
                ),
                engine="local",
            )
        if lower in {"help", "what can you do", "commands", "capabilities"}:
            return AssistantResponse(
                text=(
                    f"At your service, {user}. Here is what I can do right now:\n"
                    "• Time & date: 'what time is it'\n"
                    "• Calculator: 'calculate 25 * 48 + sqrt(144)' or '15% of 240'\n"
                    "• System status: 'system status' or 'diagnostics'\n"
                    "• Tasks: 'add task <title>', 'list tasks', 'complete task <id>', 'delete task <id>'\n"
                    "• Notes: 'note <text>', 'list notes', 'search notes <keyword>', 'delete note <id>'\n"
                    "• Timers: 'set timer for 30 seconds <label>'\n"
                    "• Workspace: 'list files', 'search files *.py', 'read file <path>'\n"
                    "• Slash commands: /help, /status, /tools, /tasks, /notes, /history, /voice, /reset, /exit"
                ),
                engine="local",
            )

        # 2. Tasks
        add_task_match = re.match(
            r"^(?:add\s+task|todo|remind\s+me\s+to)\s+(?:\[(low|normal|high)\]\s+)?(.+)$",
            raw,
            flags=re.IGNORECASE,
        )
        if add_task_match:
            priority = (add_task_match.group(1) or "normal").lower()
            title = add_task_match.group(2).strip()
            res = self.tools.execute("add_task", {"title": title, "priority": priority})
            if res.get("ok"):
                task = res["task"]
                return AssistantResponse(
                    text=f"Task #{task['id']} logged ({task['priority']} priority): {task['title']}",
                    engine="local",
                    tool_calls=[{"name": "add_task", "arguments": {"title": title, "priority": priority}, "result": res}],
                )
            return AssistantResponse(text=f"Unable to add task: {res.get('error')}", engine="local")

        if re.match(r"^(?:list|show|view|my)\s+tasks?$", lower) or lower == "tasks":
            res = self.tools.execute("list_tasks", {"include_done": True})
            tasks = res.get("tasks", [])
            if not tasks:
                return AssistantResponse(
                    text=f"Your task queue is completely clear, {user}.",
                    engine="local",
                    tool_calls=[{"name": "list_tasks", "arguments": {"include_done": True}, "result": res}],
                )
            lines = [f"Current Tasks ({len(tasks)}):"]
            for t in tasks:
                mark = "✓" if t["done"] else "○"
                lines.append(f"  {mark} #{t['id']} [{t['priority']}] {t['title']}")
            return AssistantResponse(
                text="\n".join(lines),
                engine="local",
                tool_calls=[{"name": "list_tasks", "arguments": {"include_done": True}, "result": res}],
            )

        complete_task_match = re.match(
            r"^(?:complete|finish|done|check)\s+task\s+#?(\d+)$", lower
        )
        if complete_task_match:
            task_id = int(complete_task_match.group(1))
            res = self.tools.execute("complete_task", {"task_id": task_id})
            if res.get("ok"):
                return AssistantResponse(
                    text=f"Marked task #{task_id} as completed: {res['task']['title']}",
                    engine="local",
                    tool_calls=[{"name": "complete_task", "arguments": {"task_id": task_id}, "result": res}],
                )
            return AssistantResponse(text=f"{res.get('error')}", engine="local")

        delete_task_match = re.match(r"^(?:delete|remove)\s+task\s+#?(\d+)$", lower)
        if delete_task_match:
            task_id = int(delete_task_match.group(1))
            res = self.tools.execute("delete_task", {"task_id": task_id})
            msg = (
                f"Removed task #{task_id}, {user}."
                if res.get("deleted")
                else f"Task #{task_id} was not found."
            )
            return AssistantResponse(
                text=msg,
                engine="local",
                tool_calls=[{"name": "delete_task", "arguments": {"task_id": task_id}, "result": res}],
            )

        # 5. Notes
        add_note_match = re.match(
            r"^(?:add\s+note|save\s+note|note|remember\s+that|remember)\s*:?\s+(?:#([a-zA-Z0-9_-]+)\s+)?(.+)$",
            raw,
            flags=re.IGNORECASE,
        )
        if add_note_match and not lower.startswith(("notes", "remember me")):
            tag = add_note_match.group(1) or "general"
            content = add_note_match.group(2).strip()
            res = self.tools.execute("add_note", {"content": content, "tag": tag})
            if res.get("ok"):
                note = res["note"]
                return AssistantResponse(
                    text=f"Noted (#{note['id']} [{note['tag']}]): {note['content']}",
                    engine="local",
                    tool_calls=[{"name": "add_note", "arguments": {"content": content, "tag": tag}, "result": res}],
                )

        if re.match(r"^(?:list|show|view|my)\s+notes?$", lower) or lower == "notes":
            res = self.tools.execute("list_notes", {})
            notes = res.get("notes", [])
            if not notes:
                return AssistantResponse(
                    text=f"No notes stored in memory yet, {user}.",
                    engine="local",
                    tool_calls=[{"name": "list_notes", "arguments": {}, "result": res}],
                )
            lines = [f"Saved Notes ({len(notes)}):"]
            for n in notes:
                lines.append(f"  • #{n['id']} [{n['tag']}] {n['content']}")
            return AssistantResponse(
                text="\n".join(lines),
                engine="local",
                tool_calls=[{"name": "list_notes", "arguments": {}, "result": res}],
            )

        search_notes_match = re.match(r"^(?:search|find)\s+notes?\s+(.+)$", raw, flags=re.IGNORECASE)
        if search_notes_match:
            keyword = search_notes_match.group(1).strip()
            res = self.tools.execute("search_notes", {"keyword": keyword})
            notes = res.get("notes", [])
            if not notes:
                return AssistantResponse(
                    text=f"No notes matched '{keyword}'.",
                    engine="local",
                    tool_calls=[{"name": "search_notes", "arguments": {"keyword": keyword}, "result": res}],
                )
            lines = [f"Notes matching '{keyword}' ({len(notes)}):"]
            for n in notes:
                lines.append(f"  • #{n['id']} [{n['tag']}] {n['content']}")
            return AssistantResponse(
                text="\n".join(lines),
                engine="local",
                tool_calls=[{"name": "search_notes", "arguments": {"keyword": keyword}, "result": res}],
            )

        delete_note_match = re.match(r"^(?:delete|remove)\s+note\s+#?(\d+)$", lower)
        if delete_note_match:
            note_id = int(delete_note_match.group(1))
            res = self.tools.execute("delete_note", {"note_id": note_id})
            msg = (
                f"Deleted note #{note_id}, {user}."
                if res.get("deleted")
                else f"Note #{note_id} was not found."
            )
            return AssistantResponse(
                text=msg,
                engine="local",
                tool_calls=[{"name": "delete_note", "arguments": {"note_id": note_id}, "result": res}],
            )

        # 6. Timers
        timer_match = re.match(
            r"^(?:set\s+(?:a\s+)?)?timer\s+(?:for\s+)?(\d+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\b(?:\s+(?:for\s+)?(.+))?$",
            raw,
            flags=re.IGNORECASE,
        )
        if timer_match:
            amount = int(timer_match.group(1))
            unit = timer_match.group(2).lower()
            label = (timer_match.group(3) or "Timer").strip()
            multiplier = 1 if unit.startswith("s") else (60 if unit.startswith("m") else 3600)
            seconds = amount * multiplier
            res = self.tools.execute("set_timer", {"seconds": seconds, "label": label})
            if res.get("ok"):
                return AssistantResponse(
                    text=f"Timer '{label}' armed for {amount} {unit} ({seconds}s), {user}.",
                    engine="local",
                    tool_calls=[{"name": "set_timer", "arguments": {"seconds": seconds, "label": label}, "result": res}],
                )
            return AssistantResponse(text=f"Could not set timer: {res.get('error')}", engine="local")

        # 7. Workspace Files
        list_files_match = re.match(r"^(?:list\s+files|ls)(?:\s+(.+))?$", raw, flags=re.IGNORECASE)
        if list_files_match:
            arg = (list_files_match.group(1) or ".").strip()
            res = self.tools.execute("list_files", {"path": arg})
            if not res.get("ok"):
                return AssistantResponse(text=f"{res.get('error')}", engine="local")
            entries = res["entries"]
            if not entries:
                return AssistantResponse(text=f"Directory '{arg}' is empty.", engine="local")
            lines = [f"Workspace files in '{res['path']}' ({len(entries)}):"]
            for entry in entries:
                icon = "📁" if entry["type"] == "dir" else "📄"
                size = f" ({entry['size_bytes']} B)" if entry["size_bytes"] is not None else ""
                lines.append(f"  {icon} {entry['name']}{size}")
            return AssistantResponse(
                text="\n".join(lines),
                engine="local",
                tool_calls=[{"name": "list_files", "arguments": {"path": arg}, "result": res}],
            )

        search_files_match = re.match(
            r"^(?:search|find)\s+files?\s+(.+)$", raw, flags=re.IGNORECASE
        )
        if search_files_match:
            pattern = search_files_match.group(1).strip()
            res = self.tools.execute("search_files", {"pattern": pattern})
            matches = res.get("matches", [])
            if not matches:
                return AssistantResponse(
                    text=f"No workspace files matched '{pattern}'.",
                    engine="local",
                    tool_calls=[{"name": "search_files", "arguments": {"pattern": pattern}, "result": res}],
                )
            lines = [f"Matching files for '{pattern}' ({len(matches)}):"] + [
                f"  • {m}" for m in matches
            ]
            return AssistantResponse(
                text="\n".join(lines),
                engine="local",
                tool_calls=[{"name": "search_files", "arguments": {"pattern": pattern}, "result": res}],
            )

        read_file_match = re.match(
            r"^(?:(?:read|cat)\s+(?:file\s+)?|show\s+file\s+)(\S+)$", raw, flags=re.IGNORECASE
        )
        if read_file_match:
            rel_path = read_file_match.group(1).strip()
            res = self.tools.execute("read_file_snippet", {"path": rel_path})
            if not res.get("ok"):
                return AssistantResponse(text=f"{res.get('error')}", engine="local")
            return AssistantResponse(
                text=f"--- {res['path']} ({res['lines_returned']} lines) ---\n{res['content']}",
                engine="local",
                tool_calls=[{"name": "read_file_snippet", "arguments": {"path": rel_path}, "result": res}],
            )

        # 6. Calculator (explicit command or pure math expression)
        calc_match = re.match(
            r"^(?:calculate|calc|compute|eval|what\s+is)\s+(.+?)\??$",
            raw,
            flags=re.IGNORECASE,
        )
        expr_candidate: str | None = None
        if calc_match:
            expr_candidate = calc_match.group(1).strip()
        elif re.fullmatch(r"[\d\s+\-*/().%^a-zA-Z,]+", raw) and any(ch.isdigit() for ch in raw):
            if any(op in raw for op in ("+", "-", "*", "/", "%", "^", "(")):
                expr_candidate = raw

        if expr_candidate is not None:
            res = self.tools.execute("calculate", {"expression": expr_candidate})
            if res.get("ok"):
                return AssistantResponse(
                    text=f"{expr_candidate} = {res['result']}",
                    engine="local",
                    tool_calls=[
                        {"name": "calculate", "arguments": {"expression": expr_candidate}, "result": res}
                    ],
                )

        # 7. Time / Date
        if re.search(r"\b(what(?:'s| is)? the )?(current )?(time|date|day)\b", lower):
            res = self.tools.execute("get_current_time")
            return AssistantResponse(
                text=(
                    f"It is currently {res['time']} ({res['timezone']}) on "
                    f"{res['weekday']}, {res['date']}, {user}."
                ),
                engine="local",
                tool_calls=[{"name": "get_current_time", "arguments": {}, "result": res}],
            )

        # 8. System Status
        if re.search(r"\b(system status|diagnostics|cpu|memory usage|disk usage|sysinfo)\b", lower):
            res = self.tools.execute("get_system_status")
            mem = res.get("memory")
            mem_str = (
                f"{mem['used_mb']} / {mem['total_mb']} MB ({mem['percent_used']}%)"
                if mem
                else "unavailable"
            )
            disk = res["disk"]
            stats = res["jarvis_memory"]
            text = (
                f"System Diagnostics, {user}:\n"
                f"• OS: {res['system']} {res['release']} ({res['machine']}) | Python {res['python_version']}\n"
                f"• CPU Cores: {res['cpu_count']}"
                + (
                    f" | Load Avg: {res['load_average_1m_5m_15m']}"
                    if res.get("load_average_1m_5m_15m")
                    else ""
                )
                + f"\n• Memory: {mem_str}\n"
                f"• Disk: {disk['used_gb']} / {disk['total_gb']} GB ({disk['percent_used']}% used, {disk['free_gb']} GB free)\n"
                f"• Memory Bank: {stats['open_tasks']} open task(s), {stats['notes']} note(s)"
            )
            return AssistantResponse(
                text=text,
                engine="local",
                tool_calls=[{"name": "get_system_status", "arguments": {}, "result": res}],
            )

        # 9. General conversational fallback
        return AssistantResponse(
            text=(
                f"I am currently operating in Local Fallback Mode, {user}, so free-form AI "
                "conversation requires a Gemini API key (`export GEMINI_API_KEY=...`).\n"
                "However, all local automation commands are ready — try 'system status', "
                "'what time is it', 'calculate 42 * 1337', 'add task ...', 'note ...', "
                "or type 'help' to see everything I can run offline."
            ),
            engine="local",
        )


class JarvisAssistant:
    """High-level coordinator uniting Gemini AI (via brain.py), local commands, tools, and memory."""

    def __init__(
        self,
        config: JarvisConfig,
        *,
        memory: MemoryStore | None = None,
        tools: ToolRegistry | None = None,
        gemini_client: Any | None = None,
        on_timer_complete: Any | None = None,
        retry_delay: float = RETRY_DELAY_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.memory = memory or MemoryStore(config.db_path)
        self.tools = tools or ToolRegistry(
            memory=self.memory,
            workspace_dir=config.workspace_dir,
            on_timer_complete=on_timer_complete,
        )
        self.gemini = GeminiEngine(
            config,
            self.tools,
            client=gemini_client,
            retry_delay=retry_delay,
            sleep_fn=sleep_fn,
            brain_db_path=config.data_dir / "jarvis_memory.db",
        )
        self.local = LocalFallbackEngine(config, self.tools)

    @property
    def active_mode(self) -> str:
        return f"GEMINI ({self.config.model})" if self.config.ai_available else "LOCAL FALLBACK"

    def reset_session(self) -> None:
        self.gemini.reset()

    def ask(self, prompt: str, *, announce: bool = True) -> AssistantResponse:
        cleaned = prompt.strip()
        if not cleaned:
            return AssistantResponse(
                text=f"At your service, {self.config.user_name}.",
                engine="local",
                model=LOCAL_FALLBACK_ENTRY,
            )

        self.memory.add_history("user", brain_redact(cleaned), engine="user")
        lower = cleaned.lower()

        try:
            if lower == "history":
                text = brain_format_history(limit=HISTORY_DISPLAY_LIMIT, db_path=self.gemini.brain_db_path)
                response = AssistantResponse(text=text, engine="local", model="memory")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "forget":
                res = brain_clear_memory(db_path=self.gemini.brain_db_path)
                if res["status"] == "confirmed":
                    self.reset_session()
                    msg = (
                        f"Memory cleared ({res['removed']} temporary exchange(s) quarantined & forgotten; "
                        f"{res['permanent_preserved']} permanent exchange(s) preserved)."
                    )
                elif res["status"] == "noop":
                    msg = f"No temporary exchanges to forget ({res['permanent_preserved']} permanent exchange(s) preserved)."
                elif res["status"] == "quarantine_failed":
                    msg = f"Forget aborted (quarantine verification failed): {res['error']}"
                else:
                    msg = f"Forget cancelled ({res['status']}); all exchanges preserved."
                response = AssistantResponse(
                    text=msg,
                    engine="local",
                    model="memory",
                )
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "keep conversation":
                text = brain_keep_conversation_permanent(db_path=self.gemini.brain_db_path, announce=announce)
                response = AssistantResponse(text=text, engine="local", model="keep")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "keep" or lower.startswith("keep "):
                text = brain_classify_exchange(
                    cleaned[4:].strip(),
                    "permanent",
                    db_path=self.gemini.brain_db_path,
                    announce=announce,
                )
                response = AssistantResponse(text=text, engine="local", model="keep")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "unkeep" or lower.startswith("unkeep "):
                text = brain_classify_exchange(
                    cleaned[6:].strip(),
                    "temporary",
                    db_path=self.gemini.brain_db_path,
                    announce=announce,
                )
                response = AssistantResponse(text=text, engine="local", model="unkeep")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower in {"cleanup", "cleanup --dry-run", "cleanup dry-run"}:
                text = brain_cleanup_dry_run(db_path=self.gemini.brain_db_path, announce=announce)["report"]
                response = AssistantResponse(text=text, engine="local", model="cleanup")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower.startswith("cleanup delete "):
                text = brain_cleanup_delete_exchange(
                    cleaned[15:].strip(),
                    db_path=self.gemini.brain_db_path,
                    announce=announce,
                )["message"]
                response = AssistantResponse(text=text, engine="local", model="cleanup")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower.startswith("cleanup purge "):
                text = brain_cleanup_purge_quarantined(
                    cleaned[14:].strip(),
                    db_path=self.gemini.brain_db_path,
                    announce=announce,
                )["message"]
                response = AssistantResponse(text=text, engine="local", model="cleanup")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "restore" or lower.startswith("restore "):
                sel = cleaned[7:].strip() or None
                text = brain_restore_quarantined_item(
                    sel,
                    db_path=self.gemini.brain_db_path,
                    announce=announce,
                )["message"]
                response = AssistantResponse(text=text, engine="local", model="restore")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "summarize":
                text = brain_summarize_memory(
                    client=self.gemini._client if self.config.ai_available else None,
                    db_path=self.gemini.brain_db_path,
                    announce=announce,
                )
                response = AssistantResponse(text=text, engine="gemini" if self.config.ai_available else "local", model="summarize")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "usage":
                text = brain_format_usage(db_path=self.gemini.brain_db_path)
                response = AssistantResponse(text=text, engine="local", model="usage")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "lockdown":
                text = brain_set_lockdown(True, db_path=self.gemini.brain_db_path)
                response = AssistantResponse(text=text, engine="local", model="lockdown")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "unlock":
                text = brain_set_lockdown(False, db_path=self.gemini.brain_db_path)
                response = AssistantResponse(text=text, engine="local", model="unlock")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "selfcheck":
                text = brain_run_selfcheck(
                    client=self.gemini._client if self.config.ai_available else None,
                    db_path=self.gemini.brain_db_path,
                    announce=announce,
                )
                response = AssistantResponse(text=text, engine="local", model="selfcheck")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "backupcheck":
                text = brain_run_backupcheck(announce=announce)
                response = AssistantResponse(text=text, engine="local", model="backupcheck")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "repairs":
                text = brain_format_repairs(limit=REPAIRS_LOG_LIMIT, db_path=self.gemini.brain_db_path)
                response = AssistantResponse(text=text, engine="local", model="repairs")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "rollback":
                text = brain_rollback_latest_backup()
                response = AssistantResponse(text=text, engine="local", model="rollback")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "report":
                text = brain_format_latest_report_path()
                response = AssistantResponse(text=text, engine="local", model="report")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "debate" or lower.startswith("debate "):
                problem_arg = cleaned[6:].strip()
                text = (
                    brain_debate_command(
                        problem_arg,
                        client=self.gemini._client if self.config.ai_available else None,
                        db_path=self.gemini.brain_db_path,
                        announce=announce,
                    )
                    if problem_arg
                    else "Please provide a problem after 'debate'."
                )
                response = AssistantResponse(text=text, engine="gemini" if problem_arg else "local", model="debate")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            if lower == "notify" or lower.startswith("notify "):
                msg = cleaned[6:].strip()
                text = (
                    brain_notify(msg, db_path=self.gemini.brain_db_path)
                    if msg
                    else "Please provide a message after 'notify'."
                )
                response = AssistantResponse(text=text, engine="local", model="ntfy")
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            is_local_search_cmd = bool(
                re.match(r"^search\s+(?:notes?|files?)\b", lower)
            )
            if (lower == "search" or lower.startswith("search ")) and not is_local_search_cmd:
                topic = cleaned[6:].strip()
                if not topic:
                    response = AssistantResponse(
                        text="Please provide a topic after 'search'.",
                        engine="local",
                        model="search",
                    )
                else:
                    res = brain_search_web(
                        topic,
                        models=self.gemini._ordered_models(topic) if self.config.ai_available else [LOCAL_FALLBACK_ENTRY],
                        client=self.gemini._client if self.config.ai_available else None,
                        retry_delay=self.gemini.retry_delay,
                        sleep_fn=self.gemini.sleep_fn,
                        announce=announce,
                        db_path=self.gemini.brain_db_path,
                    )
                    engine = "local" if res["model"] == LOCAL_FALLBACK_ENTRY else "gemini"
                    response = AssistantResponse(text=res["text"], engine=engine, model=res["model"])
                self.memory.add_history("assistant", brain_redact(response.text), engine=response.engine)
                return response

            response: AssistantResponse
            if self.config.ai_available:
                gemini_resp = self.gemini.ask(cleaned, announce=announce)
                if gemini_resp.engine == "gemini":
                    response = gemini_resp
                else:
                    local_resp = self.local.ask(cleaned)
                    if local_resp.tool_calls:
                        local_resp.model = LOCAL_FALLBACK_ENTRY
                        local_resp.fallback_reason = brain_redact(gemini_resp.fallback_reason) if gemini_resp.fallback_reason else None
                        response = local_resp
                    else:
                        response = gemini_resp
            else:
                response = self.local.ask(cleaned)
                response.model = LOCAL_FALLBACK_ENTRY
                if announce:
                    print(f"[JARVIS] Answered by: {LOCAL_FALLBACK_ENTRY}")
        except Exception as exc:
            repair_report = brain_self_repair(
                exc,
                command=cleaned,
                client=self.gemini._client if self.config.ai_available else None,
                db_path=self.gemini.brain_db_path,
                announce=announce,
            )
            response = AssistantResponse(
                text=brain_redact(repair_report),
                engine="local",
                model="self-repair",
                fallback_reason=brain_redact(str(exc)),
            )

        response.text = brain_redact(response.text)
        self.memory.add_history("assistant", response.text, engine=response.engine)
        return response

    def shutdown(self) -> None:
        self.tools.cancel_timers()
