import streamlit as st

import os
import time
from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="InsightMeet — AI Meeting Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Streamlit Cloud secrets → environment variables for core modules
try:
    for _key in ("MISTRAL_API_KEY", "WHISPER_MODEL", "SARVAM_API_KEY", "SARVAM_STT_MODEL"):
        if _key in st.secrets:
            os.environ.setdefault(_key, str(st.secrets[_key]))
except Exception:
    pass

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@500;600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root Variables — "Ink & Gold" premium palette ── */
:root {
    --bg: #08090d;
    --surface: #0f1116;
    --surface-2: #161923;
    --surface-3: #1d2130;
    --border: #262b3a;
    --border-soft: #1a1e2a;
    --gold: #f0b93d;
    --gold-soft: rgba(240, 185, 61, 0.12);
    --emerald: #34d399;
    --emerald-soft: rgba(52, 211, 153, 0.12);
    --violet: #9d8cff;
    --violet-soft: rgba(157, 140, 255, 0.12);
    --text: #eef0f5;
    --text-muted: #8991a6;
    --text-faint: #565d70;
    --danger: #f87171;
}

/* ── Global Reset ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

.stApp {
    background:
        radial-gradient(ellipse 900px 500px at 15% -5%, rgba(240,185,61,0.06), transparent 60%),
        radial-gradient(ellipse 900px 500px at 90% 10%, rgba(157,140,255,0.05), transparent 60%),
        var(--bg) !important;
}

[data-testid="stAppViewContainer"] > .main .block-container {
    padding-top: 2.5rem;
    max-width: 1180px;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border-soft) !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* Sidebar brand */
.brand-row { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.15rem; }
.brand-mark {
    width: 34px; height: 34px; border-radius: 9px;
    background: linear-gradient(135deg, var(--gold), #c98f1f);
    display: flex; align-items: center; justify-content: center;
    font-family: 'Fraunces', serif; font-weight: 700; font-size: 1.1rem; color: #1a1300;
    flex-shrink: 0;
}
.brand-word {
    font-family: 'Fraunces', serif; font-weight: 700; font-size: 1.25rem; letter-spacing: -0.01em;
}
.brand-word span { color: var(--gold); }
.brand-tag {
    font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; color: var(--text-faint);
    letter-spacing: 0.14em; text-transform: uppercase; margin: 0.35rem 0 1.4rem 0;
}

.side-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem; font-weight: 500; letter-spacing: 0.16em; text-transform: uppercase;
    color: var(--text-faint); margin: 1.1rem 0 0.5rem 0;
}

/* ── Headings ── */
h1, h2, h3, h4, h5, h6 { font-family: 'Fraunces', serif !important; color: var(--text) !important; }

/* ── Header bar ── */
.topbar { display: flex; align-items: flex-start; justify-content: space-between; margin-bottom: 0.4rem; }
.eyebrow {
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 500;
    color: var(--gold); letter-spacing: 0.2em; text-transform: uppercase; margin-bottom: 0.6rem;
}
.headline {
    font-family: 'Fraunces', serif; font-size: clamp(1.9rem, 3.6vw, 2.8rem);
    font-weight: 700; line-height: 1.08; margin: 0; color: var(--text);
}
.subhead {
    font-family: 'Inter', sans-serif; font-size: 0.95rem; color: var(--text-muted);
    margin-top: 0.6rem; max-width: 560px; line-height: 1.6;
}
.status-pill {
    display: inline-flex; align-items: center; gap: 0.45rem;
    padding: 0.35rem 0.8rem; border-radius: 999px;
    background: var(--surface-2); border: 1px solid var(--border);
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--text-muted);
    white-space: nowrap; margin-top: 0.3rem;
}
.status-pill .pulse { width: 7px; height: 7px; border-radius: 50%; background: var(--emerald); box-shadow: 0 0 6px var(--emerald); }

.hr-fade { height: 1px; border: none; margin: 1.7rem 0;
    background: linear-gradient(90deg, transparent, var(--border), transparent); }

/* ── Stat chips ── */
.stat-row { display: flex; gap: 0.9rem; margin: 1.2rem 0 0.4rem 0; flex-wrap: wrap; }
.stat-chip {
    flex: 1; min-width: 140px;
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px;
    padding: 0.85rem 1.1rem;
}
.stat-chip .stat-label {
    font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; letter-spacing: 0.12em;
    text-transform: uppercase; color: var(--text-faint); margin-bottom: 0.3rem;
}
.stat-chip .stat-value { font-family: 'Fraunces', serif; font-size: 1.3rem; font-weight: 600; color: var(--text); }
.stat-chip.gold .stat-value { color: var(--gold); }
.stat-chip.emerald .stat-value { color: var(--emerald); }
.stat-chip.violet .stat-value { color: var(--violet); }

/* ── Session banner ── */
.banner {
    background: linear-gradient(135deg, var(--surface-2), var(--surface));
    border: 1px solid var(--border); border-radius: 16px;
    padding: 1.6rem 1.8rem; position: relative; overflow: hidden; margin-top: 1.4rem;
}
.banner::after {
    content: ''; position: absolute; top: -40%; right: -10%; width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(240,185,61,0.10), transparent 70%);
    pointer-events: none;
}
.banner-eyebrow {
    font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; letter-spacing: 0.16em;
    text-transform: uppercase; color: var(--text-faint); margin-bottom: 0.5rem;
}
.banner-title { font-family: 'Fraunces', serif; font-size: 1.55rem; font-weight: 700; color: var(--text); line-height: 1.25; }

/* ── Cards ── */
.card {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.5rem 1.6rem;
    margin-bottom: 1rem;
}
.card-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem; font-weight: 500; letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--gold); margin-bottom: 0.9rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.card-content { font-size: 0.92rem; line-height: 1.75; color: var(--text); }

/* ── Badges ── */
.badge {
    display: inline-block; padding: 0.28rem 0.75rem; border-radius: 999px;
    font-family: 'JetBrains Mono', monospace; font-size: 0.66rem; font-weight: 500;
    letter-spacing: 0.08em; text-transform: uppercase;
}
.badge-gold    { background: var(--gold-soft);    color: var(--gold);    border: 1px solid rgba(240,185,61,0.28); }
.badge-emerald { background: var(--emerald-soft); color: var(--emerald); border: 1px solid rgba(52,211,153,0.28); }
.badge-violet  { background: var(--violet-soft);  color: var(--violet);  border: 1px solid rgba(157,140,255,0.28); }

/* ── Inputs ── */
.stTextInput > div > div > input,
.stSelectbox > div > div {
    background: var(--surface-3) !important;
    border: 1px solid var(--border) !important;
    border-radius: 9px !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 3px rgba(240,185,61,0.15) !important;
}
label, .stTextInput label, .stSelectbox label { color: var(--text-muted) !important; font-size: 0.78rem !important; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--gold), #c98f1f) !important;
    color: #1a1300 !important;
    border: none !important;
    border-radius: 9px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.86rem !important;
    padding: 0.65rem 1.4rem !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 10px 28px rgba(240,185,61,0.28) !important;
}
.stButton > button[kind="secondary"] {
    background: var(--surface-3) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}

/* ── Tabs (results navigation) ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.3rem; background: var(--surface-2); padding: 0.35rem; border-radius: 12px;
    border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    height: 2.5rem; border-radius: 8px; color: var(--text-muted) !important;
    font-family: 'Inter', sans-serif; font-weight: 600; font-size: 0.85rem;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    background: var(--surface-3) !important; color: var(--gold) !important;
}
.stTabs [data-baseweb="tab-highlight"] { background: var(--gold) !important; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.3rem; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px;
}

/* ── Progress / Pipeline stepper ── */
.stepper { display: flex; flex-direction: column; gap: 0; margin-top: 0.3rem; }
.step-row { display: flex; align-items: center; gap: 0.75rem; padding: 0.5rem 0; position: relative; }
.step-row:not(:last-child)::before {
    content: ''; position: absolute; left: 10px; top: 28px; width: 1px; height: 22px;
    background: var(--border);
}
.step-dot {
    width: 21px; height: 21px; border-radius: 50%; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center; font-size: 0.65rem;
    border: 1px solid var(--border); background: var(--surface-3); z-index: 1;
}
.step-active { border-color: var(--gold) !important; box-shadow: 0 0 8px rgba(240,185,61,0.4); animation: pulse 1.4s infinite; }
.step-done   { background: var(--emerald-soft) !important; border-color: var(--emerald) !important; color: var(--emerald); }
.step-label  { font-size: 0.8rem; color: var(--text-muted); }
.step-label.on { color: var(--text); }

@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.45; } }

/* ── Chat ── */
.chat-container {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 14px;
    padding: 1.3rem; max-height: 440px; overflow-y: auto; margin-bottom: 1rem;
}
.chat-msg { margin-bottom: 1.1rem; display: flex; gap: 0.6rem; }
.chat-msg.me { flex-direction: row-reverse; }
.chat-avatar {
    width: 28px; height: 28px; border-radius: 50%; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; font-weight: 700;
}
.avatar-me  { background: var(--gold-soft);    color: var(--gold); }
.avatar-bot { background: var(--violet-soft);  color: var(--violet); }
.chat-bubble {
    padding: 0.65rem 1rem; border-radius: 12px; font-size: 0.87rem; line-height: 1.6; max-width: 80%;
}
.bubble-me  { background: var(--gold-soft);    border: 1px solid rgba(240,185,61,0.22); }
.bubble-bot { background: var(--violet-soft);  border: 1px solid rgba(157,140,255,0.22); }

/* ── Transcript box ── */
.transcript-box {
    background: var(--surface-3); border: 1px solid var(--border); border-radius: 10px;
    padding: 1.3rem; font-size: 0.85rem; line-height: 1.85; max-height: 420px; overflow-y: auto;
    color: var(--text-muted); white-space: pre-wrap; word-break: break-word;
}

/* ── Empty state "how it works" ── */
.how-card {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 14px;
    padding: 1.4rem; text-align: left; height: 100%;
}
.how-num {
    width: 30px; height: 30px; border-radius: 8px; background: var(--gold-soft); color: var(--gold);
    display: flex; align-items: center; justify-content: center; font-family: 'Fraunces', serif;
    font-weight: 700; margin-bottom: 0.8rem;
}
.how-title { font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.02rem; margin-bottom: 0.35rem; }
.how-body { font-size: 0.82rem; color: var(--text-muted); line-height: 1.55; }

/* ── Alerts ── */
[data-testid="stAlert"] { background: var(--surface-2) !important; border: 1px solid var(--border) !important; border-radius: 10px !important; }

/* ── Misc ── */
hr { border: none !important; border-top: 1px solid var(--border) !important; margin: 1.5rem 0 !important; }
.stProgress > div > div > div { background: var(--gold) !important; }
.stSpinner > div { border-top-color: var(--gold) !important; }
[data-testid="stMarkdownContainer"] p { color: var(--text) !important; }

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--gold); }
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ──────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "processing": False,
    "pipeline_done": False,
    "pipeline_steps": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Helpers ────────────────────────────────────────────────────────────────────
STEP_DEFS = [
    ("audio",      "Audio Processing"),
    ("transcript", "Transcription"),
    ("title",      "Title Generation"),
    ("summary",    "Summarisation"),
    ("extract",    "Extraction"),
    ("rag",        "RAG Engine"),
]

def render_stepper(steps: dict):
    rows = ['<div class="stepper">']
    for i, (key, label) in enumerate(STEP_DEFS, start=1):
        s = steps.get(key, "pending")
        dot_cls = "step-active" if s == "active" else ("step-done" if s == "done" else "")
        label_cls = "on" if s != "pending" else ""
        mark = "✓" if s == "done" else str(i)
        rows.append(f"""
        <div class="step-row">
            <div class="step-dot {dot_cls}">{mark}</div>
            <span class="step-label {label_cls}">{label}</span>
        </div>""")
    rows.append('</div>')
    st.markdown("".join(rows), unsafe_allow_html=True)

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="brand-row">
        <div class="brand-mark">◆</div>
        <div class="brand-word">Insight<span>Meet</span></div>
    </div>
    <div class="brand-tag">AI Meeting Intelligence</div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="side-label">① Source</div>', unsafe_allow_html=True)
    source = st.text_input(
        "YouTube URL or File Path",
        placeholder="https://youtube.com/watch?v=...",
        label_visibility="collapsed",
    )
    uploaded_file = st.file_uploader(
        "Or upload audio/video",
        type=["mp4", "mp3", "wav", "m4a", "webm", "mkv", "mov"],
        label_visibility="collapsed",
    )

    st.markdown('<div class="side-label">② Language</div>', unsafe_allow_html=True)
    language = st.selectbox("Language", ["english", "hinglish"], index=0, label_visibility="collapsed")

    st.markdown('<div style="margin-top:1.1rem"></div>', unsafe_allow_html=True)
    run_btn = st.button("Analyse Meeting  →", use_container_width=True)

    if st.session_state.pipeline_done:
        st.markdown('<div class="side-label">③ Pipeline Status</div>', unsafe_allow_html=True)
        render_stepper(st.session_state.pipeline_steps)

# ─── Main Area — Header ──────────────────────────────────────────────────────────
status_label = "Idle"
if st.session_state.processing:
    status_label = "Processing"
elif st.session_state.pipeline_done:
    status_label = "Complete"

st.markdown(f"""
<div class="topbar">
    <div>
        <div class="eyebrow">Meeting Intelligence Suite</div>
        <div class="headline">AI Video Assistant</div>
        <div class="subhead">Transcribe, summarise, and hold a conversation with any meeting — powered by an end-to-end AI pipeline.</div>
    </div>
    <div class="status-pill"><span class="pulse"></span> {status_label}</div>
</div>
<hr class="hr-fade" />
""", unsafe_allow_html=True)

# ── Run Pipeline ────────────────────────────────────────────────────────────────
if run_btn:
    resolved_source = source.strip()
    if uploaded_file is not None:
        upload_path = os.path.join("downloads", uploaded_file.name)
        os.makedirs("downloads", exist_ok=True)
        with open(upload_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        resolved_source = upload_path

    if not resolved_source:
        st.error("Please enter a YouTube URL or upload a file.")
    else:
        st.session_state.pipeline_done = False
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {}

        progress_placeholder = st.empty()

        def update_step(key, state):
            st.session_state.pipeline_steps[key] = state

        try:
            with progress_placeholder.container():
                st.info("⚙️ Pipeline running — see sidebar for live status…")

            # Audio
            update_step("audio", "active")
            chunks = process_input(resolved_source)
            update_step("audio", "done")

            # Transcription
            update_step("transcript", "active")
            transcript = transcribe_all(chunks, language)
            update_step("transcript", "done")

            # Title
            update_step("title", "active")
            title = generate_title(transcript)
            update_step("title", "done")

            # Summary
            update_step("summary", "active")
            summary = summarize(transcript)
            update_step("summary", "done")

            # Extraction
            update_step("extract", "active")
            action_items = extract_action_items(transcript)
            decisions = extract_key_decisions(transcript)
            questions = extract_questions(transcript)
            update_step("extract", "done")

            # RAG
            update_step("rag", "active")
            rag_chain = build_rag_chain(transcript)
            update_step("rag", "done")

            st.session_state.result = {
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "rag_chain": rag_chain,
            }

            st.session_state.pipeline_done = True

            progress_placeholder.success("✅ Analysis complete!")

            time.sleep(0.5)

            progress_placeholder.empty()

            st.rerun()

        except Exception as e:

            for k in ["audio", "transcript", "title", "summary", "extract", "rag"]:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "pending"

            err_text = str(e)
            if "403" in err_text or type(e).__name__ == "DownloadError":
                progress_placeholder.error(
                    "YouTube blocked the download from this cloud server (403). "
                    "Download the video on your PC and upload the file in the sidebar instead."
                )
            else:
                progress_placeholder.error(f"❌ {type(e).__name__}: {e}")
            st.exception(e)

# ── Results ──────────────────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result

    word_count = len(str(r["transcript"]).split())

    # Session banner + stat chips
    st.markdown(f"""
    <div class="banner">
        <div class="banner-eyebrow">Session Title</div>
        <div class="banner-title">{r['title']}</div>
    </div>
    <div class="stat-row">
        <div class="stat-chip gold"><div class="stat-label">Language</div><div class="stat-value">{language.title()}</div></div>
        <div class="stat-chip emerald"><div class="stat-label">Transcript Length</div><div class="stat-value">{word_count:,} words</div></div>
        <div class="stat-chip violet"><div class="stat-label">Chat Turns</div><div class="stat-value">{len(st.session_state.chat_history)//2}</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="margin-top:1.6rem"></div>', unsafe_allow_html=True)

    tab_summary, tab_actions, tab_decisions, tab_questions, tab_transcript, tab_chat = st.tabs(
        ["📋  Summary", "✅  Action Items", "🔑  Key Decisions", "❓  Open Questions", "📝  Transcript", "💬  Chat"]
    )

    with tab_summary:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">📋 Executive Summary</div>
            <div class="card-content">{r['summary']}</div>
        </div>""", unsafe_allow_html=True)

    with tab_actions:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">✅ Action Items</div>
            <div class="card-content">{r['action_items']}</div>
        </div>""", unsafe_allow_html=True)

    with tab_decisions:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">🔑 Key Decisions</div>
            <div class="card-content">{r['key_decisions']}</div>
        </div>""", unsafe_allow_html=True)

    with tab_questions:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">❓ Open Questions</div>
            <div class="card-content">{r['open_questions']}</div>
        </div>""", unsafe_allow_html=True)

    with tab_transcript:
        st.markdown(f'<div class="transcript-box">{r["transcript"]}</div>', unsafe_allow_html=True)

    with tab_chat:
        st.markdown('<div class="side-label" style="margin-top:0">Chat with your meeting</div>', unsafe_allow_html=True)

        if st.session_state.chat_history:
            chat_html = '<div class="chat-container">'
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    chat_html += f"""
                    <div class="chat-msg me">
                        <div class="chat-avatar avatar-me">You</div>
                        <div class="chat-bubble bubble-me">{msg['content']}</div>
                    </div>"""
                else:
                    chat_html += f"""
                    <div class="chat-msg">
                        <div class="chat-avatar avatar-bot">AI</div>
                        <div class="chat-bubble bubble-bot">{msg['content']}</div>
                    </div>"""
            chat_html += '</div>'
            st.markdown(chat_html, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="card" style="text-align:center;padding:2.2rem">
                <div style="font-size:1.8rem;margin-bottom:0.5rem">💬</div>
                <div style="color:var(--text-muted);font-size:0.85rem">Ask anything about your meeting transcript</div>
            </div>""", unsafe_allow_html=True)

        chat_col1, chat_col2 = st.columns([5, 1], gap="small")
        with chat_col1:
            user_input = st.text_input("Your question", placeholder="What were the main decisions made?", label_visibility="collapsed")
        with chat_col2:
            send_btn = st.button("Send →", use_container_width=True)

        if send_btn and user_input.strip():
            with st.spinner("Thinking…"):
                answer = ask_question(r["rag_chain"], user_input.strip())
            st.session_state.chat_history.append({"role": "user",      "content": user_input.strip()})
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()

        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat", type="secondary"):
                st.session_state.chat_history = []
                st.rerun()

else:
    # Empty state
    st.markdown('<div style="margin-top:1rem"></div>', unsafe_allow_html=True)
    e1, e2, e3 = st.columns(3, gap="medium")
    with e1:
        st.markdown("""
        <div class="how-card">
            <div class="how-num">1</div>
            <div class="how-title">Paste a source</div>
            <div class="how-body">Drop a YouTube URL or a local file path into the sidebar.</div>
        </div>""", unsafe_allow_html=True)
    with e2:
        st.markdown("""
        <div class="how-card">
            <div class="how-num">2</div>
            <div class="how-title">Run the analysis</div>
            <div class="how-body">Choose a language and hit Analyse — transcription, summary and extraction happen automatically.</div>
        </div>""", unsafe_allow_html=True)
    with e3:
        st.markdown("""
        <div class="how-card">
            <div class="how-num">3</div>
            <div class="how-title">Chat with it</div>
            <div class="how-body">Ask follow-up questions and get answers grounded in the transcript via RAG.</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div style="margin-top:1.6rem;display:flex;gap:0.6rem;flex-wrap:wrap">'
                '<span class="badge badge-gold">Transcription</span>'
                '<span class="badge badge-emerald">Summarisation</span>'
                '<span class="badge badge-violet">RAG Chat</span>'
                '</div>', unsafe_allow_html=True)