"""A short key-click sound, so a press can be felt without looking."""

from __future__ import annotations

import logging
import math
import random
import struct
import wave
from pathlib import Path

logger = logging.getLogger(__name__)

_CLICK_PATH = Path(__file__).resolve().parent.parent / "assets" / "key_click.wav"
_SAMPLE_RATE = 44100
_CLICK_SECONDS = 0.025


def _ensure_click_file() -> None:
    """Create the click, a brief decaying burst of noise, if it is missing."""
    if _CLICK_PATH.exists():
        return
    rng = random.Random(7)
    count = int(_SAMPLE_RATE * _CLICK_SECONDS)
    samples = (
        int(12000 * math.exp(-i / (count * 0.18)) * rng.uniform(-1.0, 1.0))
        for i in range(count)
    )
    with wave.open(str(_CLICK_PATH), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(_SAMPLE_RATE)
        file.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))


def play_key_click() -> None:
    """Play the click without blocking the tracking loop."""
    try:
        import winsound

        _ensure_click_file()
        winsound.PlaySound(
            str(_CLICK_PATH),
            winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
        )
    except (ImportError, OSError, RuntimeError):
        logger.debug("Key click sound unavailable.", exc_info=True)
