"""SourceMind AI: YouTube transcript analysis and animated explainer video pipeline.

Compatible with the app.py interface supplied by the user.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import Callable, Any
from urllib.parse import urlparse, parse_qs

import requests
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

# These models use the Gemini Developer API (API key), not Vertex AI enterprise auth.
MODEL_NAME = "gemini-2.5-flash"
TTS_MODEL = "gemini-2.5-flash-preview-tts"

class PipelineError(RuntimeError):
    """A safe, user-displayable pipeline error."""


def validate_youtube_url(url: str) -> str:
    """Validate and normalize a standard YouTube video URL."""
    if not isinstance(url, str) or not url.strip():
        raise PipelineError("Please paste a YouTube video URL.")
    raw = url.strip()
    parsed = urlparse(raw if "://" in raw else "https://" + raw)
    host = (parsed.hostname or "").lower()
    video_id = ""
    if host in {"youtu.be", "www.youtu.be"}:
        video_id = parsed.path.strip("/").split("/")[0]
    elif host in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif parsed.path.startswith(("/shorts/", "/embed/", "/live/")):
            video_id = parsed.path.split("/")[2] if len(parsed.path.split("/")) > 2 else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id or ""):
        raise PipelineError("That does not look like a valid YouTube video URL. Paste a link such as https://www.youtube.com/watch?v=XXXXXXXXXXX")
    return f"https://www.youtube.com/watch?v={video_id}"


def _video_id(url: str) -> str:
    return parse_qs(urlparse(url).query).get("v", [""])[0]


def _get_video_title(url: str) -> str:
    try:
        response = requests.get("https://www.youtube.com/oembed", params={"url": url, "format": "json"}, timeout=15)
        response.raise_for_status()
        return str(response.json().get("title") or "YouTube Video")
    except Exception:
        return "YouTube Video Summary"


def _get_transcript(url: str) -> str:
    """Fetch available captions/transcript; do not download the video itself."""
    vid = _video_id(url)
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        api = YouTubeTranscriptApi()
        # New youtube-transcript-api interface.
        try:
            transcript = api.fetch(vid, languages=["en", "ur", "hi"])
        except TypeError:
            transcript = api.fetch(vid)
        rows = list(transcript)
        pieces = []
        for row in rows:
            if isinstance(row, dict):
                txt = row.get("text", "")
                start = row.get("start", 0)
            else:
                txt = getattr(row, "text", "")
                start = getattr(row, "start", 0)
            txt = re.sub(r"\s+", " ", str(txt)).strip()
            if txt:
                stamp = int(float(start or 0))
                pieces.append(f"[{stamp // 60:02d}:{stamp % 60:02d}] {txt}")
        transcript_text = "\n".join(pieces)
        if len(transcript_text.strip()) < 80:
            raise ValueError("The available transcript is too short.")
        return transcript_text[:100000]
    except Exception as exc:
        raise PipelineError(
            "I could not retrieve captions for this video. Make sure it is public and has captions/transcript available. "
            "Some videos block transcript access or have captions disabled. Technical detail: " + str(exc)[:350]
        ) from exc
