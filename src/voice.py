"""Speech-to-text helper using Groq Whisper (primary backend).

Behaviour notes:
- Groq Whisper is NOT streaming; we approximate live typing by restarting
  MediaRecorder every ~2.5s and transcribing each standalone chunk, appending
  text as each response arrives.
- Web Speech API (used in the frontend component) is natively streaming
  (interimResults=true) and yields the "typed as spoken" UX when Groq is
  unavailable or fails.
"""

from __future__ import annotations

import io
import os

import requests

GROQ_API_KEY_ENV = "GROQ_API_KEY"
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/audio/transcriptions"
DEFAULT_MODEL = "whisper-large-v3-turbo"


def get_groq_api_key() -> str | None:
    """Read GROQ_API_KEY from env (Streamlit secrets also map to env in Cloud)."""
    env_key = os.environ.get(GROQ_API_KEY_ENV)
    if env_key and env_key.strip():
        return env_key.strip()

    try:
        import streamlit as st

        secret_key = st.secrets.get(GROQ_API_KEY_ENV)
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        pass

    return None


def transcribe_groq(
    audio_bytes: bytes,
    *,
    filename: str = "audio.webm",
    model: str = DEFAULT_MODEL,
    language: str = "en",
    api_key: str | None = None,
) -> str:
    """
    Send audio_bytes to Groq Whisper and return the transcript string.
    Raise RuntimeError on missing key or any HTTP/network error so the caller
    can trigger the Web Speech fallback.
    """
    key = (api_key or get_groq_api_key() or "").strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY not configured")
    if not audio_bytes:
        return ""

    mime_type = "audio/webm"
    lower_name = filename.lower()
    if lower_name.endswith(".ogg"):
        mime_type = "audio/ogg"
    elif lower_name.endswith(".mp4") or lower_name.endswith(".m4a"):
        mime_type = "audio/mp4"
    elif lower_name.endswith(".wav"):
        mime_type = "audio/wav"

    files = {"file": (filename, io.BytesIO(audio_bytes), mime_type)}
    data = {"model": model, "language": language, "response_format": "json"}
    try:
        r = requests.post(
            GROQ_ENDPOINT,
            headers={"Authorization": f"Bearer {key}"},
            files=files,
            data=data,
            timeout=30,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Groq STT request failed: {exc}") from exc

    if r.status_code >= 400:
        raise RuntimeError(f"Groq STT failed: {r.status_code} {r.text[:200]}")

    try:
        payload = r.json()
    except ValueError as exc:
        raise RuntimeError(f"Groq STT returned invalid JSON: {exc}") from exc

    return (payload.get("text") or "").strip()
