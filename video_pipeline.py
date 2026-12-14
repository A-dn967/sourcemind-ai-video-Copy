"""YouTube-to-summary-video pipeline for SourceMind AI.

Uses Gemini video understanding + Gemini TTS + Pillow + FFmpeg.
The generated MP4 contains original slide graphics and narration, not copied YouTube footage.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import textwrap
import wave
from pathlib import Path
from typing import Callable, Optional

from PIL import Image, ImageDraw, ImageFont

MODEL_NAME = "gemini-3.8-flash"
TTS_MODEL = "gemini-3.8-flash-tts"
WIDTH, HEIGHT = 1280, 720
FPS = 24

class PipelineError(RuntimeError):
    """Friendly, user-displayable pipeline error."""


def validate_youtube_url(url: str) -> str:
    if not isinstance(url, str):
        raise PipelineError("Please paste a YouTube video URL.")
    url = url.strip()
    patterns = [
        r"(?:https?://)?(?:www\.)?youtube\.com/watch\?(?:[^#\s]*&)?v=([A-Za-z0-9_-]{11})",
        r"(?:https?://)?youtu\.be/([A-Za-z0-9_-]{11})",
        r"(?:https?://)?(?:www\.)?youtube\.com/(?:shorts|embed)/([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return f"https://www.youtube.com/watch?v={match.group(1)}"
    raise PipelineError("That URL is not recognized. Paste a standard YouTube watch, youtu.be, Shorts, or embed link.")


def _get_client(api_key: str):
    if not api_key:
        raise PipelineError("Gemini API key is missing. Add GEMINI_API_KEY to Streamlit Secrets.")
    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except ImportError as exc:
        raise PipelineError("Google GenAI SDK is missing. Run: pip install -r requirements.txt") from exc


def _duration_instructions(duration: str) -> str:
    return {
        "1–2 minutes": "Create 3 to 4 scenes and approximately 150–230 spoken words.",
        "3–5 minutes": "Create 5 to 7 scenes and approximately 400–600 spoken words.",
        "5–10 minutes": "Create 8 to 12 scenes and approximately 700–1100 spoken words.",
    }.get(duration, "Create 5 to 7 scenes and approximately 400–600 spoken words.")


def _parse_json_response(raw: str) -> dict:
    if not raw:
        raise PipelineError("Gemini returned an empty analysis.")
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                raise PipelineError("Gemini's response was not valid JSON. Please try again.") from exc
        else:
            raise PipelineError("Gemini's response was not valid JSON. Please try again.") from exc
    return _validate_analysis(data)


def _validate_analysis(data: dict) -> dict:
    required = ["title", "summary", "key_points", "scenes"]
    if not isinstance(data, dict) or any(k not in data for k in required):
        raise PipelineError("Gemini did not return all required summary fields.")
    if not isinstance(data["scenes"], list) or not data["scenes"]:
        raise PipelineError("Gemini did not create any narration scenes.")
    scenes = []
    for item in data["scenes"]:
        if not isinstance(item, dict):
            continue
        heading = str(item.get("heading", "Key idea")).strip()[:90]
        narration = str(item.get("narration", "")).strip()
        bullets = item.get("bullets", [])
        if not narration:
            continue
        if not isinstance(bullets, list):
            bullets = []
        scenes.append({
            "heading": heading or "Key idea",
            "narration": narration,
            "bullets": [str(x).strip()[:120] for x in bullets[:4] if str(x).strip()],
        })
    if not scenes:
        raise PipelineError("Gemini returned scenes without narration.")
    return {
        "title": str(data["title"]).strip()[:120] or "YouTube summary",
        "summary": str(data["summary"]).strip(),
        "key_points": [str(x).strip() for x in data["key_points"][:10] if str(x).strip()]
            if isinstance(data["key_points"], list) else [],
        "scenes": scenes,
    }


def analyze_youtube_video(api_key: str, youtube_url: str, duration: str = "3–5 minutes") -> dict:
    """Ask Gemini to analyze a public YouTube URL and return a scene script."""
    clean_url = validate_youtube_url(youtube_url)
    client = _get_client(api_key)
    prompt = f"""
Analyze the complete YouTube video supplied with this request. Base the result on the actual video,
not assumptions from its title or URL. If you cannot access or understand the video, return a concise
explanation instead of inventing its content.

Create an educational animated-explainer summary video script.
{_duration_instructions(duration)}

Return ONLY valid JSON with exactly these top-level keys:
{{
  "title": "short accurate title",
  "summary": "a concise but useful summary of the video",
  "key_points": ["important point 1", "important point 2"],
  "scenes": [
    {{
      "heading": "short scene heading",
      "narration": "natural spoken narration, no stage directions",
      "bullets": ["short visual point", "short visual point"]
    }}
  ]
}}

Rules:
- Cover the video's central ideas, important explanations, examples, and conclusion.
- Do not invent facts, names, statistics, or quotations.
- Use clear beginner-friendly language.
- Avoid repeating the same point in multiple scenes.
- Make narration flow naturally from scene to scene.
- Use 3 to 12 scenes depending on the requested length.
- Keep bullet points short enough to fit on a 16:9 slide.
"""
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                {
                    "file_data": {
                        "file_uri": clean_url,
                        "mime_type": "video/mp4",
                    }
                },
                prompt,
            ],
            config={"temperature": 0.25, "response_mime_type": "application/json"},
        )
        raw = getattr(response, "text", None)
        if not raw:
            raise PipelineError("Gemini could not read this video. Try a public video with accessible content.")
        return _parse_json_response(raw)
    except PipelineError:
        raise
    except Exception as exc:
        message = str(exc)
        if "403" in message or "PERMISSION_DENIED" in message:
            raise PipelineError("Gemini cannot access this YouTube video. Check that it is public and available in your region.") from exc
        if "429" in message or "RESOURCE_EXHAUSTED" in message:
            raise PipelineError("Gemini API quota or rate limit reached. Wait and try again, or check your Google AI Studio quota.") from exc
        raise PipelineError(f"Gemini video analysis failed: {message[:500]}") from exc


def _font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _wrap_lines(draw, text: str, font, max_width: int):
    words = str(text).split()
    lines, current = [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def create_scene_image(title: str, heading: str, bullets: list[str], narration: str, index: int, total: int, output_path: str):
    """Create one 1280x720 explainer slide with a readable scene caption."""
    img = Image.new("RGB", (WIDTH, HEIGHT), (12, 18, 34))
    draw = ImageDraw.Draw(img)
    # Subtle geometric decoration, generated locally (no external image dependency).
    draw.rounded_rectangle((40, 35, WIDTH - 40, HEIGHT - 35), radius=28, outline=(48, 65, 96), width=2)
    draw.ellipse((1000, -150, 1400, 250), fill=(35, 47, 91))
    draw.ellipse((-180, 520, 240, 940), fill=(34, 55, 75))
    draw.rounded_rectangle((78, 76, 240, 88), radius=6, fill=(129, 102, 255))
    draw.text((78, 112), f"SOURCEMIND AI  •  SCENE {index}/{total}", font=_font(20, True), fill=(166, 180, 210))
    title_font = _font(42, True)
    title_lines = _wrap_lines(draw, heading, title_font, 1050)[:2]
    y = 190
    for line in title_lines:
        draw.text((78, y), line, font=title_font, fill=(248, 250, 252))
        y += 58

    bullet_font = _font(25)
    bullet_y = y + 30
    for bullet in bullets[:3]:
        draw.rounded_rectangle((82, bullet_y + 9, 94, bullet_y + 21), radius=5, fill=(129, 102, 255))
        lines = _wrap_lines(draw, bullet, bullet_font, 950)[:2]
        for line in lines:
            draw.text((116, bullet_y), line, font=bullet_font, fill=(206, 216, 234))
            bullet_y += 36
        bullet_y += 15

    # Scene-level captions: concise readable narration excerpt.
    caption = narration.strip()
    if len(caption) > 230:
        caption = caption[:227].rsplit(" ", 1)[0] + "..."
    draw.rounded_rectangle((70, 535, WIDTH - 70, 650), radius=18, fill=(25, 34, 56), outline=(66, 82, 116), width=1)
    cap_font = _font(19)
    cap_lines = _wrap_lines(draw, caption, cap_font, WIDTH - 150)[:3]
    cy = 558
    for line in cap_lines:
        draw.text((95, cy), line, font=cap_font, fill=(226, 232, 244))
        cy += 27
    draw.text((78, 670), str(title)[:75], font=_font(15), fill=(130, 146, 175))
    img.save(output_path, format="PNG", optimize=True)


def _extract_audio_bytes(response) -> tuple[bytes, str]:
    """Find first generated audio part from Gemini TTS response."""
    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                return inline.data, getattr(inline, "mime_type", "audio/wav")
    raise PipelineError("Gemini TTS did not return audio. Try again or choose another voice.")


def _write_wav(audio_data: bytes, mime_type: str, destination: str):
    """Save WAV output, or wrap raw 24kHz mono PCM if returned by the API."""
    if mime_type and "wav" in mime_type.lower() and audio_data[:4] == b"RIFF":
        Path(destination).write_bytes(audio_data)
        return
    # Gemini raw L16 audio is 24kHz, signed 16-bit, mono.
    with wave.open(destination, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(audio_data)


def synthesize_narration(api_key: str, text: str, voice_name: str, output_path: str):
    if not text.strip():
        raise PipelineError("A narration scene is empty.")
    client = _get_client(api_key)
    try:
        from google.genai import types
        response = client.models.generate_content(
            model=TTS_MODEL,
            contents=f"Read this narration clearly and naturally, in a friendly educational presenter voice. Do not add or omit words:\n\n{text}",
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                    )
                ),
            ),
        )
        audio_data, mime_type = _extract_audio_bytes(response)
        _write_wav(audio_data, mime_type, output_path)
    except PipelineError:
        raise
    except Exception as exc:
        raise PipelineError(f"Voice generation failed: {str(exc)[:400]}") from exc


def _ffmpeg_path() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise PipelineError("FFmpeg helper is missing. Install requirements.txt again.") from exc


def _run_ffmpeg(command: list[str]):
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise PipelineError(f"Could not start FFmpeg: {exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "Unknown FFmpeg error")[-1800:]
        raise PipelineError(f"Video rendering failed. FFmpeg says: {detail}")


def generate_summary_video(
    api_key: str,
    analysis: dict,
    voice_name: str = "Kore",
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> str:
    """Create a narrated MP4; returns a path in a temporary output directory."""
    analysis = _validate_analysis(analysis)
    ffmpeg = _ffmpeg_path()
    output_dir = Path(tempfile.mkdtemp(prefix="sourcemind_"))
    scene_files = []

    def report(pct, message):
        if progress_callback:
            progress_callback(pct, message)

    total = len(analysis["scenes"])
    for idx, scene in enumerate(analysis["scenes"], start=1):
        report(int((idx - 1) / total * 85), f"Generating narration and scene {idx}/{total}...")
        wav_path = str(output_dir / f"voice_{idx:02d}.wav")
        image_path = str(output_dir / f"scene_{idx:02d}.png")
        mp4_path = str(output_dir / f"scene_{idx:02d}.mp4")

        synthesize_narration(api_key, scene["narration"], voice_name, wav_path)
        create_scene_image(
            analysis["title"], scene["heading"], scene["bullets"],
            scene["narration"], idx, total, image_path
        )
        command = [
            ffmpeg, "-y", "-loop", "1", "-framerate", str(FPS), "-i", image_path,
            "-i", wav_path, "-c:v", "libx264", "-preset", "ultrafast",
            "-tune", "stillimage", "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
            mp4_path,
        ]
        _run_ffmpeg(command)
        scene_files.append(mp4_path)

    report(90, "Combining scenes into the final MP4...")
    concat_file = output_dir / "concat.txt"
    concat_file.write_text(
        "".join(f"file '{Path(p).as_posix()}'\n" for p in scene_files),
        encoding="utf-8",
    )
    final_path = output_dir / "sourcemind_summary.mp4"
    _run_ffmpeg([
        ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-c", "copy", "-movflags", "+faststart", str(final_path),
    ])
    if not final_path.exists() or final_path.stat().st_size < 10_000:
        raise PipelineError("The final video file was not created correctly. Please try again.")
    report(100, "Finished!")
    return str(final_path)
