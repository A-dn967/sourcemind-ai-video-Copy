# SourceMind AI — YouTube to Summary Video

Paste a public YouTube URL. Gemini analyzes the video and writes a scene-by-scene summary script. Gemini TTS narrates each scene. Pillow creates explainer slides, and FFmpeg combines the slides and narration into an MP4.

## What this version does
- Accepts YouTube watch, youtu.be, Shorts and embed URLs.
- Sends the YouTube URL to Gemini for video understanding.
- Produces a summary, key points and a scene-by-scene narration script.
- Generates voice narration with Gemini TTS.
- Creates 1280x720 explainer slides with scene captions.
- Combines scenes and narration into a downloadable MP4.
- Supports 1–2, 3–5 and 5–10 minute script targets.

## Important video access limits
Gemini must be able to access the YouTube video. Public availability in a browser does not guarantee API access. Private, restricted, age-gated, region-blocked or otherwise inaccessible videos can fail. Video understanding has model/context/quota limits; very long videos may be rejected or incompletely processed. The app reports access errors instead of inventing a summary.

This starter app creates original animated-style slides and narration. It does not download or reuse the original YouTube footage. Scene captions are displayed on the slides; they are not word-by-word karaoke subtitles.

## Files
```text
sourcemind_video/
├── app.py
├── video_pipeline.py
├── requirements.txt
├── runtime.txt
├── packages.txt
├── .gitignore
├── README.md
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
└── tests/
    └── test_pipeline.py
```

## Prerequisites
- Python 3.11
- A Gemini API key from https://aistudio.google.com/app/apikey
- A machine with enough memory and temporary disk space for video rendering

## Run on Windows
1. Extract the ZIP.
2. Open the extracted `sourcemind_video` folder.
3. Click the File Explorer address bar, type `cmd`, and press Enter.
4. Create an environment:
   ```bat
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   ```
5. Install packages:
   ```bat
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Create `.streamlit\secrets.toml` (copy `secrets.toml.example`) and set:
   ```toml
   GEMINI_API_KEY = "YOUR_REAL_KEY"
   ```
7. Run tests:
   ```bat
   python -m pytest -q
   ```
8. Start:
   ```bat
   streamlit run app.py
   ```
9. Open `http://localhost:8501` if the browser does not open automatically.

## Get a Gemini key
Open https://aistudio.google.com/app/apikey and create a key. Keep it secret.

The same Gemini API key is used for video analysis and Gemini TTS. Model access, quota and billing depend on your Google AI Studio project and current availability.

## GitHub upload
1. Create a repository named `sourcemind-ai-video`.
2. Upload the contents of this folder (not just the ZIP).
3. Keep `app.py` and `video_pipeline.py` at the repository root.
4. Include `.streamlit/config.toml`, `requirements.txt`, `runtime.txt`, `packages.txt`, `README.md`, and `tests/`.
5. Do not upload `.streamlit/secrets.toml`, API keys, or generated MP4 files.
6. Commit changes.

## Streamlit Community Cloud deployment
1. Open https://share.streamlit.io and sign in with GitHub.
2. Click Create app.
3. Choose your repository, `main` branch, and main file `app.py`.
4. In Advanced settings, choose Python 3.11 if available.
5. In Secrets, paste:
   ```toml
   GEMINI_API_KEY = "YOUR_REAL_KEY"
   ```
6. Deploy.
7. If deployment fails, open Manage app → Logs and inspect the first error.

## Testing
Run `python -m pytest -q`. Tests cover URL validation, JSON parsing, script validation, and slide generation. They do not call Gemini or YouTube, and do not test a live API key.

## Reliability and deployment notes
- Streamlit Community Cloud is suitable for a prototype, not guaranteed long-running video rendering. The app must remain open while generating.
- Large/long videos can exceed model limits, API quotas, or Streamlit execution limits.
- For a production service, move rendering to a background worker and store generated videos in durable object storage.
- Add user authentication, rate limits, per-user quotas and retention controls before opening this app publicly.
- The generated scene captions are not precise word-level subtitles. Word-level subtitles require forced alignment or timestamped TTS output.
- Do not use copyrighted source footage/music without permission. This project generates its own slide visuals and narration.
