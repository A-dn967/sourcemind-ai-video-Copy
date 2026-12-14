import json
import pytest
from video_pipeline import (
    validate_youtube_url, _parse_json_response, _validate_analysis,
    create_scene_image, WIDTH, HEIGHT,
)

def test_standard_youtube_url():
    assert validate_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

def test_short_youtube_url():
    assert validate_youtube_url("https://youtu.be/dQw4w9WgXcQ") == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

def test_invalid_youtube_url():
    with pytest.raises(Exception):
        validate_youtube_url("https://example.com/not-youtube")

def test_parse_json_and_scene_validation():
    raw = json.dumps({
        "title": "Test",
        "summary": "A test summary",
        "key_points": ["Point one"],
        "scenes": [{"heading": "Intro", "narration": "Hello world", "bullets": ["One"]}]
    })
    data = _parse_json_response(raw)
    assert data["title"] == "Test"
    assert data["scenes"][0]["narration"] == "Hello world"

def test_invalid_analysis_is_rejected():
    with pytest.raises(Exception):
        _validate_analysis({"title": "No scenes", "summary": "x", "key_points": [], "scenes": []})

def test_scene_image_created(tmp_path):
    path = tmp_path / "slide.png"
    create_scene_image("Video title", "Important idea", ["First point", "Second point"],
                       "This is the spoken narration for the scene.", 1, 1, str(path))
    from PIL import Image
    image = Image.open(path)
    assert image.size == (WIDTH, HEIGHT)
    assert path.stat().st_size > 1000
