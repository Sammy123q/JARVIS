"""Interactive terminal UI and command-line entrypoint for JARVIS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from jarvis import __version__
from jarvis.ai import AssistantResponse, JarvisAssistant
from jarvis.config import DEFAULT_MODEL, JarvisConfig
from jarvis.voice import VoiceEngine

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    HAS_RICH = True
except ImportError:  # pragma: no cover - fallback when rich is not installed
    HAS_RICH = False
    Console = None  # type: ignore[assignment]
    Panel = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]
    Text = None  # type: ignore[assignment]


class TerminalRenderer:
    """Renders JARVIS output with Rich styling when available, or plain text otherwise."""

    def __init__(self, *, plain: bool = False) -> None:
        self.use_rich = HAS_RICH and not plain
        self.console = Console() if self.use_rich else None

    def show_banner(self, assistant: JarvisAssistant, voice: VoiceEngine) -> None:
        stats = assistant.memory.stats()
        summary = (
            f"Mode      : {assistant.active_mode}\n"
            f"Workspace : {assistant.config.workspace_dir}\n"
            f"Memory    : {stats['open_tasks']} open task(s) | {stats['notes']} note(s)\n"
            f"Voice     : {voice.status_summary()}\n"
            f"Commands  : /help, /status, /tools, /tasks, /notes, /history, /voice, /reset, /exit"
        )
        if self.console is not None and Panel is not None:
            header = Text(f"J.A.R.V.I.S.  v{__version__}", style="bold cyan")
            self.console.print(
                Panel(
                    summary,
                    title=header,
                    subtitle="[dim]Type a message or /help[/dim]",
                    border_style="cyan",
                )
            )
        else:
            print(f"=== J.A.R.V.I.S. v{__version__} ===")
            print(summary)
            print("=" * 40)

    def show_response(self, response: AssistantResponse) -> None:
        tag = response.model or ("GEMINI" if response.engine == "gemini" else "LOCAL")
        if self.console is not None and Panel is not None:
            border = "bright_cyan" if response.engine == "gemini" else "blue"
            title = f"[bold cyan]JARVIS[/bold cyan] [dim]({tag})[/dim]"
            if response.tool_calls:
                used = ", ".join(tc["name"] for tc in response.tool_calls)
                title += f" [dim]• tools: {used}[/dim]"
            self.console.print(Panel(response.text, title=title, border_style=border))
            if response.fallback_reason:
                self.console.print(
                    f"[yellow]Note:[/yellow] Switched to local fallback ({response.fallback_reason})"
                )
        else:
            print(f"\n[JARVIS | {tag}]")
            print(response.text)
            if response.fallback_reason:
                print(f"(Switched to local fallback: {response.fallback_reason})")

    def show_info(self, message: str, *, title: str = "INFO") -> None:
        if self.console is not None:
            self.console.print(f"[cyan][{title}][/cyan] {message}")
        else:
            print(f"[{title}] {message}")

    def show_warning(self, message: str) -> None:
        if self.console is not None:
            self.console.print(f"[yellow][WARN][/yellow] {message}")
        else:
            print(f"[WARN] {message}")

    def show_tools(self, assistant: JarvisAssistant) -> None:
        specs = assistant.tools.list_tools()
        if self.console is not None and Table is not None:
            table = Table(title="Registered JARVIS Tools", border_style="cyan")
            table.add_column("Tool", style="bold cyan")
            table.add_column("Description", style="white")
            for spec in specs:
                table.add_row(spec.name, spec.description)
            self.console.print(table)
        else:
            print("Registered JARVIS Tools:")
            for spec in specs:
                print(f"  - {spec.name}: {spec.description}")

    def show_history(self, assistant: JarvisAssistant, limit: int = 16) -> None:
        entries = assistant.memory.list_history(limit=limit)
        if not entries:
            self.show_info("Conversation history is empty.")
            return
        if self.console is not None and Table is not None:
            table = Table(title=f"Recent History (last {len(entries)})", border_style="blue")
            table.add_column("Time", style="dim", no_wrap=True)
            table.add_column("Role", style="cyan", no_wrap=True)
            table.add_column("Engine", style="dim", no_wrap=True)
            table.add_column("Message")
            for item in entries:
                snippet = item.content if len(item.content) <= 120 else item.content[:117] + "..."
                table.add_row(item.created_at, item.role, item.engine, snippet)
            self.console.print(table)
        else:
            for item in entries:
                print(f"[{item.created_at}] {item.role} ({item.engine}): {item.content}")


def _handle_slash_command(
    raw: str,
    assistant: JarvisAssistant,
    voice: VoiceEngine,
    renderer: TerminalRenderer,
) -> bool:
    """Execute a REPL slash command. Returns False if the session should exit."""
    parts = raw.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/exit", "/quit", "/q"}:
        renderer.show_info(f"Powering down. Goodbye, {assistant.config.user_name}.", title="JARVIS")
        return False

    if cmd == "/help":
        renderer.show_info(
            "Slash commands:\n"
            "  /help            Show this command reference\n"
            "  /status          Display runtime and system status\n"
            "  /tools           List all built-in automation tools\n"
            "  /tasks           Show current tasks\n"
            "  /notes           Show saved notes\n"
            "  /history         Show recent conversation log\n"
            "  /clear           Clear stored conversation history\n"
            "  /reset           Reset Gemini conversation thread\n"
            "  /model [name]    Show or switch Gemini model (e.g. gemini-helium, gemini-4-neon)\n"
            "  /voice [on|off]  Toggle spoken TTS output\n"
            "  /listen          Capture a single voice command via microphone\n"
            "  /exit            Exit JARVIS"
        )
        return True

    if cmd == "/status":
        renderer.show_banner(assistant, voice)
        return True

    if cmd == "/tools":
        renderer.show_tools(assistant)
        return True

    if cmd == "/tasks":
        renderer.show_response(assistant.local.ask("list tasks"))
        return True

    if cmd == "/notes":
        renderer.show_response(assistant.local.ask("list notes"))
        return True

    if cmd == "/history":
        renderer.show_history(assistant)
        return True

    if cmd == "/clear":
        removed = assistant.memory.clear_history()
        assistant.reset_session()
        renderer.show_info(f"Cleared {removed} history record(s) and reset session.")
        return True

    if cmd == "/reset":
        assistant.reset_session()
        renderer.show_info("Started a fresh conversation thread.")
        return True

    if cmd == "/model":
        if not arg:
            renderer.show_info(
                f"Active model: {assistant.config.model} (mode: {assistant.active_mode})"
            )
        else:
            assistant.config.model = arg
            assistant.reset_session()
            renderer.show_info(f"Switched model to '{arg}' and reset thread.")
        return True

    if cmd == "/voice":
        if arg.lower() in {"on", "true", "1"}:
            voice.enabled = True
        elif arg.lower() in {"off", "false", "0"}:
            voice.enabled = False
        else:
            voice.enabled = not voice.enabled
        renderer.show_info(f"Voice status: {voice.status_summary()}")
        return True

    if cmd == "/listen":
        if not voice.capabilities.can_listen:
            renderer.show_warning(
                "Microphone speech recognition is unavailable. Install optional voice deps: "
                "pip install -e '.[voice]'"
            )
            return True
        renderer.show_info("Listening...", title="MIC")
        spoken = voice.listen()
        if not spoken:
            renderer.show_warning("No speech detected.")
            return True
        renderer.show_info(f"Heard: {spoken}", title="MIC")
        response = assistant.ask(spoken)
        renderer.show_response(response)
        voice.speak(response.text)
        return True

    renderer.show_warning(f"Unknown command '{cmd}'. Type /help for available commands.")
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jarvis",
        description="J.A.R.V.I.S. — Python CLI & Voice AI Assistant (Gemini API + Offline Local Fallback)",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Optional one-shot command or question. Omit to launch interactive mode.",
    )
    parser.add_argument(
        "--once",
        metavar="PROMPT",
        help="Run a single prompt and exit.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Gemini model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force built-in Local Fallback Mode even if GEMINI_API_KEY is set.",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Enable spoken Text-to-Speech output when a local TTS backend is available.",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Workspace directory for file inspection tools (default: current directory).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory for JARVIS SQLite memory database (default: ~/.jarvis).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output for one-shot commands.",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Disable Rich formatting and use plain terminal output.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    renderer = TerminalRenderer(plain=args.plain or args.as_json)

    def _on_timer_done(label: str, seconds: int) -> None:
        renderer.show_info(f"Timer complete: '{label}' ({seconds}s elapsed)!", title="TIMER")

    config = JarvisConfig.load(
        model=args.model,
        data_dir=args.data_dir,
        workspace_dir=args.workspace,
        voice_enabled=True if args.voice else None,
        offline_only=args.offline,
    )
    voice = VoiceEngine(enabled=config.voice_enabled)
    assistant = JarvisAssistant(config, on_timer_complete=_on_timer_done)

    one_shot = args.once or (" ".join(args.prompt).strip() if args.prompt else "")
    try:
        if one_shot:
            response = assistant.ask(one_shot, announce=not args.as_json)
            if args.as_json:
                print(json.dumps(response.to_dict(), indent=2))
            else:
                renderer.show_response(response)
                voice.speak(response.text)
            return 0

        renderer.show_banner(assistant, voice)
        while True:
            try:
                user_input = input("\nYou > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                renderer.show_info(f"Session closed, {config.user_name}.", title="JARVIS")
                break

            if not user_input:
                continue

            if user_input.startswith("/"):
                if not _handle_slash_command(user_input, assistant, voice, renderer):
                    break
                continue

            if user_input.lower() in {"exit", "quit", "bye", "goodbye"}:
                renderer.show_info(f"Standing down. Goodbye, {config.user_name}.", title="JARVIS")
                break

            response = assistant.ask(user_input)
            renderer.show_response(response)
            voice.speak(response.text)
        return 0
    finally:
        assistant.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
