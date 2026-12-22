"""Emotion → TTS style instruction, so face and voice agree (ARCHITECTURE §3.4)."""

from __future__ import annotations

STYLES: dict[str, str] = {
    "neutral": "",
    "happy": "warm and smiling",
    "excited": "bright, excited and a little faster",
    "laughing": "amused, with a light laugh in the voice",
    "shy": "soft, gentle and a little hesitant",
    "curious": "curious, with a questioning lilt",
    "surprised": "surprised, slightly higher pitch",
    "confused": "puzzled and unsure",
    "worried": "concerned and gentle",
    "sad": "quiet and a little sad",
    "proud": "confident and pleased",
    "sleepy": "soft, slow and drowsy",
    "determined": "clear, focused and steady",
}


def style_for(emotion: str | None, base_style: str) -> str | None:
    """Combine the persona's base voice style with the emotion's delivery."""
    parts = [p for p in (base_style.strip(), STYLES.get(emotion or "neutral", "")) if p]
    return "; ".join(parts) or None
