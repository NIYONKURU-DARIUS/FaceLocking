# src/tts_speaker.py
"""
Non-blocking Text-to-Speech speaker for face tracking events.

Engine priority (auto-detected at startup):
  1. pyttsx3          – if installed in the venv   (pip install pyttsx3)
  2. ctypes SAPI COM  – built-in on every Windows 7+ machine, zero extra installs
  3. Disabled         – if neither is available (e.g. Linux without espeak)

The chosen engine runs on a dedicated daemon thread so the main vision loop
is never blocked by speech synthesis.

Usage:
    speaker = TTSSpeaker(enabled=True, rate=180)
    speaker.say("Target found")
    ...
    speaker.close()   # optional — daemon thread dies with the process anyway
"""
from __future__ import annotations

import queue
import threading
from typing import Optional

# ---------------------------------------------------------------------------
# Internal engine helpers
# ---------------------------------------------------------------------------

def _make_pyttsx3_engine(rate: int, volume: float):
    """Return a callable say(text) using pyttsx3, or raise ImportError."""
    import pyttsx3  # type: ignore
    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    engine.setProperty("volume", volume)

    def _say(text: str) -> None:
        engine.say(text)
        engine.runAndWait()

    return _say, engine


def _make_sapi_engine(rate: int, volume: float):
    """Return a callable say(text) using Windows SAPI via ctypes COM.

    Works on every Windows 7+ machine with no extra packages.
    Raises OSError if SAPI is not available.
    """
    import ctypes
    import ctypes.wintypes

    # Bootstrap COM on this thread
    ctypes.windll.ole32.CoInitialize(None)

    # CLSID_SpVoice  = {96749377-3391-11D2-9EE3-00C04F797396}
    # IID_ISpVoice   = {6C44DF74-72B9-4992-A1EC-EF996E0422D4}
    CLSID_SpVoice = "{96749377-3391-11D2-9EE3-00C04F797396}"
    IID_ISpVoice  = "{6C44DF74-72B9-4992-A1EC-EF996E0422D4}"

    # Create via CoCreateInstance through comtypes-lite path:
    # We use PowerShell as a zero-dependency subprocess so we don't need
    # comtypes, win32com, or pyttsx3 at all.
    import subprocess, sys

    def _say(text: str) -> None:
        # Each call spins a tiny hidden PowerShell process (<120 ms overhead).
        # Acceptable for event-driven speech (blink, smile, found/lost).
        safe = text.replace("'", "")  # strip single quotes to avoid injection
        subprocess.Popen(
            [
                "powershell", "-NoProfile", "-WindowStyle", "Hidden",
                "-Command",
                f"Add-Type -AssemblyName System.Speech; "
                f"$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Rate={max(-10, min(10, (rate-175)//15))}; "
                f"$s.Speak('{safe}');",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=0x08000000,  # CREATE_NO_WINDOW
        )

    return _say, None  # no engine object to keep


def _pick_engine(rate: int, volume: float):
    """Auto-detect best available TTS engine."""
    try:
        say_fn, engine = _make_pyttsx3_engine(rate, volume)
        return say_fn, engine, "pyttsx3"
    except Exception:
        pass

    try:
        say_fn, _ = _make_sapi_engine(rate, volume)
        return say_fn, None, "sapi-powershell"
    except Exception:
        pass

    return None, None, "none"


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class TTSSpeaker:
    """Thread-safe, non-blocking TTS wrapper.

    If *enabled* is False every call is a no-op so the rest of the code
    doesn't need ``if`` guards scattered everywhere.

    Attributes:
        engine_name: 'pyttsx3', 'sapi-powershell', or 'none'
    """

    def __init__(self, enabled: bool = True, rate: int = 175, volume: float = 1.0):
        self.enabled = enabled
        self.engine_name = "none"
        self._q: queue.Queue[Optional[str]] = queue.Queue()
        self._say_fn = None

        if not enabled:
            return

        say_fn, self._engine_obj, name = _pick_engine(rate, volume)
        if say_fn is None:
            print("[TTS] No TTS engine available — voice feedback disabled.", flush=True)
            self.enabled = False
            return

        self._say_fn = say_fn
        self.engine_name = name
        print(f"[TTS] Using engine: {name}", flush=True)

        self._thread = threading.Thread(
            target=self._worker, daemon=True, name="tts-worker"
        )
        self._thread.start()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def say(self, text: str) -> None:
        """Queue *text* for speech (non-blocking).

        If the queue already has 2 pending items the new message is dropped
        so that spoken feedback never lags far behind reality.
        """
        if self.enabled and self._q.qsize() < 2:
            self._q.put_nowait(text)

    def close(self) -> None:
        """Signal the worker thread to exit cleanly."""
        if self.enabled:
            self._q.put(None)  # sentinel

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                break
            try:
                self._say_fn(item)
            except Exception:
                pass  # never crash the worker — just skip the utterance

