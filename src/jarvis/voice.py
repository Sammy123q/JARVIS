"""Optional speech synthesis (TTS) and speech recognition (STT) adapter for JARVIS."""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass


_PS_SPEAK = (
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "$s.Speak([Console]::In.ReadToEnd())"
)


@dataclass(slots=True)
class VoiceCapabilities:
    tts_backend: str | None
    stt_backend: str | None

    @property
    def can_speak(self) -> bool:
        return self.tts_backend is not None

    @property
    def can_listen(self) -> bool:
        return self.stt_backend is not None


class VoiceEngine:
    """Gracefully degrades on headless servers where no audio backends exist."""

    def __init__(self, *, enabled: bool = False) -> None:
        self.enabled = enabled
        self._engine = None
        self.capabilities = self._probe_backends()

    def _probe_backends(self) -> VoiceCapabilities:
        tts_backend: str | None = None
        stt_backend: str | None = None

        try:
            import pyttsx3  # noqa: F401

            tts_backend = "pyttsx3"
        except Exception:
            for cmd in ("say", "espeak-ng", "espeak"):
                if shutil.which(cmd):
                    tts_backend = cmd
                    break
            else:
                # Windows ships System.Speech, reachable through PowerShell (no extra install).
                if sys.platform == "win32":
                    for cmd in ("powershell", "pwsh"):
                        if shutil.which(cmd):
                            tts_backend = cmd
                            break

        try:
            import speech_recognition  # noqa: F401

            stt_backend = "speech_recognition"
        except Exception:
            stt_backend = None

        return VoiceCapabilities(tts_backend=tts_backend, stt_backend=stt_backend)

    def speak(self, text: str) -> bool:
        """Speak text aloud when voice output is enabled and a backend is available."""
        if not self.enabled or not text.strip():
            return False
        backend = self.capabilities.tts_backend
        if backend is None:
            return False

        spoken = " ".join(text.strip().splitlines())
        if len(spoken) > 500:
            spoken = spoken[:497] + "..."

        try:
            if backend == "pyttsx3":
                import pyttsx3

                if self._engine is None:
                    self._engine = pyttsx3.init()
                    self._engine.setProperty("rate", 175)
                self._engine.say(spoken)
                self._engine.runAndWait()
                return True

            if backend in {"powershell", "pwsh"}:
                # Text goes via stdin so it is never parsed as code or command options.
                result = subprocess.run(
                    [backend, "-NoProfile", "-NonInteractive", "-Command", _PS_SPEAK],
                    input=spoken,
                    text=True,
                    capture_output=True,
                    timeout=60,
                )
                return result.returncode == 0

            if backend in {"say", "espeak-ng", "espeak"}:
                # "--" stops text starting with "-" from being parsed as an option.
                subprocess.run(
                    [backend, "--", spoken],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                )
                return True
        except Exception:
            return False
        return False

    def listen(self, *, timeout: int = 5) -> str | None:
        """Capture spoken input from the default microphone if SpeechRecognition is installed."""
        if self.capabilities.stt_backend != "speech_recognition":
            return None
        try:
            import speech_recognition as sr

            recognizer = sr.Recognizer()
            with sr.Microphone() as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.4)
                audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=12)
            return recognizer.recognize_google(audio)
        except Exception:
            return None

    def status_summary(self) -> str:
        state = "ON" if self.enabled else "OFF"
        tts = self.capabilities.tts_backend or "unavailable"
        stt = self.capabilities.stt_backend or "unavailable"
        return f"{state} (TTS: {tts}, STT: {stt})"
