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
        raise PipelineError(f"Could not initialize Gemini. Check google-genai in requirements.txt. Details: {exc}") from exc


def analyze_youtube_video(api_key: str, url: str, duration: str) -> dict:
    """Analyze a public YouTube video directly with Gemini (no caption scraping)."""
    url = validate_youtube_url(url)
    title = _get_video_title(url)

    if duration.startswith("1"):
        target_scenes, target_words = 5, "180–260"
    elif duration.startswith("5"):
        target_scenes, target_words = 12, "650–900"
    else:
        target_scenes, target_words = 8, "350–550"

    prompt = f"""
Analyze the actual video supplied with this request, including its spoken audio
and visual content. Create an accurate explainer summary. Do not invent facts.
Return ONLY valid JSON with this exact structure:
{{
 "summary": "2-4 concise paragraphs",
 "key_points": ["5-8 short useful points"],
 "scenes": [
   {{"heading":"short heading","narration":"natural spoken narration","visual":"simple original slide visual direction"}}
 ]
}}
Create about {target_scenes} scenes and roughly {target_words} narration words total.
Make the narration clear, engaging, and faithful to the video. Include important
ideas and examples from the video. Do not claim to quote exact words unless sure.
Video title from YouTube metadata: {title}
Requested summary length: {duration}
"""
    try:
        client = _client(api_key)
        from google.genai import types

        # Gemini can ingest a public YouTube URL as a video part. This avoids
        # scraping captions from Streamlit Cloud, which YouTube may block.
        video_part = types.Part.from_uri(file_uri=url, mime_type="video/mp4")
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[video_part, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.35,
            ),
        )
        raw = response.text or ""
        # Be tolerant of fenced JSON in case a model returns it despite JSON mode.
        raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.IGNORECASE)
        data = json.loads(raw)
        scenes = data.get("scenes")
        if not isinstance(scenes, list) or not scenes:
            raise ValueError("Gemini returned no narration scenes.")

        clean_scenes = []
        for scene in scenes[:14]:
            if not isinstance(scene, dict):
                continue
            heading = str(scene.get("heading", "Key idea")).strip()[:100]
            narration = str(scene.get("narration", "")).strip()
            visual = str(scene.get("visual", "")).strip()
            if narration:
                clean_scenes.append({
                    "heading": heading or "Key idea",
                    "narration": narration,
                    "visual": visual,
                })
        if not clean_scenes:
            raise ValueError("Gemini returned empty narration.")

        return {
            "title": title,
            "summary": str(data.get("summary", "")).strip(),
            "key_points": [
                str(x).strip() for x in data.get("key_points", [])
                if str(x).strip()
            ][:10],
            "scenes": clean_scenes,
        }
    except PipelineError:
        raise
    except Exception as exc:
        detail = str(exc)
        raise PipelineError(
            "Gemini could not access or analyze this YouTube video directly. "
            "Use a public video that is playable without signing in and try again. "
            "Gemini's YouTube URL input can also be restricted by video availability, "
            "region, account, or API access. Technical detail: " + detail[:450]
        ) from exc


def _font(size: int, bold: bool = False):
    candidates = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "C:/Windows/Fonts/arialbd.ttf"] if bold else
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "C:/Windows/Fonts/arial.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _make_slide(path: Path, title: str, heading: str, narration: str, index: int, total: int):
    width, height = 1280, 720
    img = Image.new("RGB", (width, height), (11, 16, 32))
    draw = ImageDraw.Draw(img)
    # Original abstract explainer artwork.
    draw.rounded_rectangle((55, 55, 1225, 665), radius=32, fill=(20, 31, 55), outline=(53, 73, 112), width=3)
    draw.ellipse((940, -150, 1370, 280), fill=(37, 54, 104))
    draw.ellipse((-180, 500, 280, 950), fill=(42, 32, 89))
    draw.text((95, 88), "SOURCEMIND AI  •  VIDEO EXPLAINER", font=_font(22, True), fill=(124, 170, 255))
    draw.text((95, 145), title[:75], font=_font(28, True), fill=(210, 222, 245))
    draw.rounded_rectangle((95, 220, 1185, 500), radius=24, fill=(29, 45, 76))
    draw.text((135, 255), heading[:80], font=_font(43, True), fill=(255, 255, 255))
    lines = textwrap.wrap(re.sub(r"\s+", " ", narration), width=58)
    y = 330
    for line in lines[:4]:
        draw.text((138, y), line, font=_font(25), fill=(205, 216, 235))
        y += 43
    draw.rounded_rectangle((95, 555, 1185, 615), radius=16, fill=(38, 57, 94))
    draw.text((125, 570), f"SCENE {index} OF {total}", font=_font(21, True), fill=(157, 190, 255))
    draw.text((1040, 570), "SourceMind AI", font=_font(20), fill=(180, 195, 220))
    img.save(path, "PNG")


def _write_audio(path: Path, data: bytes, mime_type: str = ""):
    # Gemini 2.5 Flash TTS returns raw 24 kHz, 16-bit PCM in its inline audio part.
    if data[:4] == b"RIFF":
        path.write_bytes(data)
        return
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(data)


def _generate_tts(client, text: str, voice_name: str, path: Path):
    from google.genai import types
    prompt = "Read the following as clear, natural educational documentary narration. " \
             "Use a steady pace, warm confident tone, and natural pauses:\n\n" + text
    try:
        response = client.models.generate_content(
            model=TTS_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=voice_name
                        )
                    )
                ),
            ),
        )
        parts = response.candidates[0].content.parts if response.candidates else []
        for part in parts or []:
            inline = getattr(part, "inline_data", None)
            if inline and inline.data:
                data = inline.data
                if isinstance(data, str):
                    import base64
                    data = base64.b64decode(data)
                _write_audio(path, bytes(data), getattr(inline, "mime_type", "") or "")
                return
        raise ValueError("Gemini returned no audio data.")
    except Exception as exc:
        raise PipelineError(f"Voice generation failed: {str(exc)[:500]}") from exc


def generate_summary_video(api_key: str, analysis: dict, voice_name: str = "Kore",
                           progress_callback: Callable[[int, str], None] | None = None) -> str:
    """Create an MP4 from original slide graphics and Gemini-generated narration."""
    def report(pct, message):
        if progress_callback:
            progress_callback(int(pct), message)

    scenes = analysis.get("scenes") or []
    if not scenes:
        raise PipelineError("There are no narration scenes to render. Analyze the video again.")
    client = _client(api_key)
    work = Path(tempfile.mkdtemp(prefix="sourcemind_"))
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    segment_files = []
    try:
        total = len(scenes)
        for i, scene in enumerate(scenes, 1):
            report(int((i - 1) / total * 70), f"Generating narration and scene {i}/{total}...")
            image_path = work / f"scene_{i:02d}.png"
            audio_path = work / f"audio_{i:02d}.wav"
            video_path = work / f"segment_{i:02d}.mp4"
            _make_slide(image_path, str(analysis.get("title", "Video Summary")),
                        str(scene.get("heading", f"Scene {i}")),
                        str(scene.get("narration", "")), i, total)
            _generate_tts(client, str(scene.get("narration", "")), voice_name, audio_path)
            # Each scene image stays on screen for the full narration duration.
            cmd = [
                ffmpeg, "-y", "-loop", "1", "-framerate", "25", "-i", str(image_path),
                "-i", str(audio_path), "-c:v", "libx264", "-preset", "veryfast",
                "-tune", "stillimage", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(video_path)
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            if result.returncode != 0 or not video_path.exists():
                raise RuntimeError("FFmpeg could not render a scene: " + result.stderr[-700:])
            segment_files.append(video_path)
        report(80, "Combining scenes into the final MP4...")
        concat_file = work / "concat.txt"
        with concat_file.open("w", encoding="utf-8") as f:
            for item in segment_files:
                safe = str(item).replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{safe}'\n")
        output = work / "sourcemind_summary.mp4"
        cmd = [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
               "-c", "copy", "-movflags", "+faststart", str(output)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0 or not output.exists():
            raise RuntimeError("FFmpeg could not combine the scenes: " + result.stderr[-700:])
        report(100, "Your summary video is ready!")
        return str(output)
    except PipelineError:
        raise
    except Exception as exc:
        raise PipelineError(f"Could not create the summary video: {str(exc)[:700]}") from exc
