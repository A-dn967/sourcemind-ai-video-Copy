"""SourceMind AI YouTube transcript analysis and explainer-video pipeline."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import textwrap
import wave
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse, parse_qs

import requests
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

MODEL_NAME = "gemini-3.5-flash-lite"
TTS_MODEL = "gemini-2.5-flash-preview-tts"


class PipelineError(RuntimeError):
    """A safe, user-displayable pipeline error."""


def validate_youtube_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise PipelineError("Please paste a YouTube video URL.")
    parsed = urlparse(url.strip() if "://" in url else "https://" + url.strip())
    host = (parsed.hostname or "").lower()
    video_id = ""
    if host in {"youtu.be", "www.youtu.be"}:
        video_id = parsed.path.strip("/").split("/")[0]
    elif host in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif parsed.path.startswith(("/shorts/", "/embed/", "/live/")):
            bits = parsed.path.strip("/").split("/")
            video_id = bits[1] if len(bits) > 1 else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id or ""):
        raise PipelineError("Please enter a valid YouTube link, such as https://www.youtube.com/watch?v=XXXXXXXXXXX")
    return f"https://www.youtube.com/watch?v={video_id}"


def _video_id(url: str) -> str:
    return parse_qs(urlparse(url).query).get("v", [""])[0]


def _get_video_title(url: str) -> str:
    try:
        r = requests.get("https://www.youtube.com/oembed",
                         params={"url": url, "format": "json"}, timeout=15)
        r.raise_for_status()
        return str(r.json().get("title") or "YouTube Video")
    except Exception:
        return "YouTube Video Summary"


def _get_transcript(url: str) -> str:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        api = YouTubeTranscriptApi()
        try:
            transcript = api.fetch(_video_id(url), languages=["en", "ur", "hi"])
        except TypeError:
            transcript = api.fetch(_video_id(url))
        rows = list(transcript)
        pieces = []
        for row in rows:
            if isinstance(row, dict):
                txt, start = row.get("text", ""), row.get("start", 0)
            else:
                txt, start = getattr(row, "text", ""), getattr(row, "start", 0)
            txt = re.sub(r"\s+", " ", str(txt)).strip()
            if txt:
                stamp = max(0, int(float(start or 0)))
                pieces.append(f"[{stamp // 60:02d}:{stamp % 60:02d}] {txt}")
        result = "\n".join(pieces)
        if len(result) < 80:
            raise ValueError("The transcript is empty or too short.")
        return result[:90000]
    except Exception as exc:
        raise PipelineError(
            "Could not retrieve captions for this video. Use a public video with captions enabled. "
            "Some videos block transcript access. Details: " + str(exc)[:250]
        ) from exc


def _client(api_key: str):
    if not api_key:
        raise PipelineError("GEMINI_API_KEY is missing. Add it in Streamlit Secrets.")
    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except Exception as exc:
