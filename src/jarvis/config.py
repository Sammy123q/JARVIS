"""Configuration loading and defaults for JARVIS."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional if dotenv not installed
    load_dotenv = None


DEFAULT_MODEL = "gemini-helium"
DEFAULT_SYSTEM_INSTRUCTION = (
    "You are J.A.R.V.I.S. (Just A Rather Very Intelligent System), a sharp, calm, "
    "witty, and highly capable AI assistant inspired by Tony Stark's personal AI. "
    "Address the user respectfully (using their configured title when natural), "
    "keep responses concise and actionable for a terminal interface, and use your "
    "registered tools whenever the user asks about time, calculations, system status, "
    "notes, tasks, timers, or workspace files."
)


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class JarvisConfig:
    """Runtime settings for a JARVIS session."""

    gemini_api_key: str | None = None
    model: str = DEFAULT_MODEL
    user_name: str = "Sir"
    data_dir: Path = field(default_factory=lambda: Path.home() / ".jarvis")
    workspace_dir: Path = field(default_factory=Path.cwd)
    voice_enabled: bool = False
    offline_only: bool = False
    system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION

    @classmethod
    def load(
        cls,
        *,
        env_file: Path | None = None,
        model: str | None = None,
        data_dir: Path | None = None,
        workspace_dir: Path | None = None,
        voice_enabled: bool | None = None,
        offline_only: bool = False,
    ) -> "JarvisConfig":
        """Load configuration from .env and environment variables with optional overrides."""
        if load_dotenv is not None:
            if env_file is not None:
                load_dotenv(dotenv_path=env_file, override=False)
            else:
                load_dotenv(override=False)

        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip() or None
        resolved_model = (model or os.getenv("JARVIS_MODEL") or DEFAULT_MODEL).strip()
        resolved_user = (os.getenv("JARVIS_USER_NAME") or "Sir").strip() or "Sir"

        raw_data_dir = os.getenv("JARVIS_DATA_DIR", "").strip()
        resolved_data_dir = (
            Path(data_dir).expanduser().resolve()
            if data_dir is not None
            else (
                Path(raw_data_dir).expanduser().resolve()
                if raw_data_dir
                else (Path.home() / ".jarvis").resolve()
            )
        )
        resolved_workspace = (
            Path(workspace_dir).expanduser().resolve()
            if workspace_dir is not None
            else Path.cwd().resolve()
        )
        resolved_voice = (
            voice_enabled
            if voice_enabled is not None
            else _parse_bool(os.getenv("JARVIS_VOICE_ENABLED"), default=False)
        )

        instruction = (
            f"{DEFAULT_SYSTEM_INSTRUCTION} "
            f"The user prefers to be addressed as '{resolved_user}'."
        )

        return cls(
            gemini_api_key=api_key,
            model=resolved_model,
            user_name=resolved_user,
            data_dir=resolved_data_dir,
            workspace_dir=resolved_workspace,
            voice_enabled=resolved_voice,
            offline_only=offline_only,
            system_instruction=instruction,
        )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jarvis.db"

    @property
    def ai_available(self) -> bool:
        return bool(self.gemini_api_key) and not self.offline_only
