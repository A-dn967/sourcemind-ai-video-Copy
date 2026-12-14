import os
import streamlit as st
from video_pipeline import (
    validate_youtube_url, analyze_youtube_video, generate_summary_video,
    PipelineError, MODEL_NAME, TTS_MODEL,
)

st.set_page_config(
    page_title="SourceMind AI | YouTube Video Summarizer",
    page_icon="🎬",
    layout="wide",
)

st.markdown("""
<style>
.stApp {background: #0b1020;}
.block-container {max-width: 1100px; padding-top: 2rem;}
.hero {padding: 1.5rem; border: 1px solid #28334b; border-radius: 18px;
       background: linear-gradient(120deg,#172554,#111827 65%,#24113d);}
.hero h1 {font-size: 2.25rem; margin: 0;}
.hero p {color: #cbd5e1; margin-bottom: 0;}
div[data-testid="stMetric"] {background:#151e30; padding:14px; border-radius:12px;}
</style>
""", unsafe_allow_html=True)

def get_secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return os.getenv(name, default)

st.markdown(
    '<div class="hero"><h1>🎬 SourceMind AI</h1>'
    '<p>Turn a YouTube video into a narrated, animated summary video.</p></div>',
    unsafe_allow_html=True,
)
st.write("")

with st.sidebar:
    st.header("Video settings")
    duration = st.selectbox("Summary length", ["1–2 minutes", "3–5 minutes", "5–10 minutes"], index=1)
    voice = st.selectbox("Narrator voice", ["Kore", "Aoede", "Puck", "Charon", "Fenrir", "Zephyr"], index=0)
    st.caption("The generated MP4 uses original slide graphics, AI narration and scene captions.")
    st.divider()
    st.caption(f"Analysis model: {MODEL_NAME}")
    st.caption(f"Speech model: {TTS_MODEL}")

api_key = get_secret("GEMINI_API_KEY")
if not api_key:
    st.warning("Add GEMINI_API_KEY in Streamlit Secrets before generating. For local testing, add it to .streamlit/secrets.toml.")

url = st.text_input("Paste a public YouTube video URL", placeholder="https://www.youtube.com/watch?v=...")
col1, col2 = st.columns([1, 4])
with col1:
    make_video = st.button("Analyze & create video", type="primary", use_container_width=True, disabled=not bool(api_key and url.strip()))
with col2:
    st.caption("Best results: public videos with clear speech. Gemini must be able to access the video.")

if make_video:
    try:
        clean_url = validate_youtube_url(url)
        progress = st.progress(0, text="Connecting to Gemini...")
        status = st.empty()

        status.info("Step 1/3 — Gemini is analyzing the YouTube video. Longer videos can take longer.")
        analysis = analyze_youtube_video(api_key, clean_url, duration)
        progress.progress(35, text="Video analyzed")

        st.session_state["last_analysis"] = analysis
        with st.expander("Preview AI summary and narration script", expanded=True):
            st.subheader(analysis["title"])
            st.write(analysis["summary"])
            st.markdown("**Key takeaways**")
            for point in analysis["key_points"]:
                st.write(f"• {point}")
            st.markdown("**Narration scenes**")
            for i, scene in enumerate(analysis["scenes"], 1):
                st.markdown(f"**Scene {i}: {scene['heading']}**")
                st.write(scene["narration"])

        status.info("Step 2/3 — Creating narration and animated scenes. Please keep this page open.")
        output_path = generate_summary_video(
            api_key=api_key,
            analysis=analysis,
            voice_name=voice,
            progress_callback=lambda pct, msg: progress.progress(35 + int(pct * 0.65), text=msg),
        )
        progress.progress(100, text="Your summary video is ready!")
        status.success("Step 3/3 — Video generated successfully.")
        st.session_state["last_video_path"] = str(output_path)
        st.session_state["last_video_title"] = analysis["title"]
    except PipelineError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
        st.caption("Open Streamlit → Manage app → Logs for technical details.")

if st.session_state.get("last_video_path"):
    video_path = st.session_state["last_video_path"]
    if os.path.exists(video_path):
        st.divider()
        st.subheader("Your generated summary video")
        with open(video_path, "rb") as f:
            video_bytes = f.read()
        st.video(video_bytes)
        safe_name = "".join(c for c in st.session_state.get("last_video_title", "summary") if c.isalnum() or c in " -_").strip()
        st.download_button(
            "⬇ Download MP4",
            data=video_bytes,
            file_name=f"{safe_name[:60] or 'youtube_summary'}_summary.mp4",
            mime="video/mp4",
            type="primary",
        )

st.divider()
st.caption("SourceMind AI creates a new explainer-style video. It does not download or re-upload the original YouTube footage.")
