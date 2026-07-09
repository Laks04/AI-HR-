"""
AI HR — Streamlit frontend.

Views: Auth (login/register) -> Dashboard (new interview + recent history)
-> live Interview (text or voice) -> Results (feedback + resume insights)
-> History (list + detail + delete).

Auth: JWT access token held in `st.session_state` only (memory for this
browser tab/session) — never written to browser storage. Every API call
attaches it as `Authorization: Bearer <token>`. A 401 from any call logs
the user out and returns them to the Auth view.
"""
import os

import httpx
import streamlit as st
import streamlit.components.v1 as components
from audio_recorder_streamlit import audio_recorder

API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="AI HR - Interview Coach", page_icon="🧑‍💼", layout="centered")

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .aihr-header { display:flex; align-items:center; gap:0.6rem; margin-bottom:0.2rem; }
    .aihr-title { font-size:1.9rem; font-weight:800; background:linear-gradient(90deg,#6d28d9,#2563eb);
                  -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
    .aihr-sub { color:#6b7280; margin-bottom:1.2rem; }
    .aihr-card { border:1px solid #e5e7eb; border-radius:12px; padding:1rem 1.2rem; margin-bottom:0.8rem; background:#fafafa; }
    .aihr-badge { display:inline-block; padding:0.15rem 0.6rem; border-radius:999px; font-size:0.78rem; font-weight:600; }
    .badge-yes { background:#dcfce7; color:#166534; }
    .badge-no { background:#fee2e2; color:#991b1b; }
    .badge-mixed { background:#fef3c7; color:#92400e; }
    .badge-progress { background:#dbeafe; color:#1e40af; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _brand():
    st.markdown(
        '<div class="aihr-header"><span style="font-size:2rem;">🧑‍💼</span>'
        '<span class="aihr-title">AI HR</span></div>'
        '<div class="aihr-sub">Your multi-agent interview coach — analyze, research, practice, improve.</div>',
        unsafe_allow_html=True,
    )


def _verdict_badge(verdict: str) -> str:
    v = (verdict or "").lower()
    cls = "badge-progress"
    if "strong yes" in v or v == "yes" or "leaning yes" in v:
        cls = "badge-yes"
    elif "leaning no" in v:
        cls = "badge-mixed"
    elif "no" in v:
        cls = "badge-no"
    return f'<span class="aihr-badge {cls}">{verdict or "In progress"}</span>'


# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
_DEFAULTS = {
    "token": None,
    "email": None,
    "display_name": None,
    "page": "auth",
    "thread_id": None,
    "chat": [],
    "complete": False,
    "feedback": None,
    "resume_analysis": None,
    "last_spoken_question": None,
    "viewing_history_id": None,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
def _headers():
    h = {}
    if st.session_state.token:
        h["Authorization"] = f"Bearer {st.session_state.token}"
    return h


def _logout():
    for k, v in _DEFAULTS.items():
        st.session_state[k] = v


def api(method: str, path: str, **kwargs):
    try:
        resp = httpx.request(method, f"{API_BASE}{path}", headers=_headers(), timeout=90, **kwargs)
    except httpx.RequestError as e:
        st.error(f"Could not reach the AI HR backend at {API_BASE}: {e}")
        return None
    if resp.status_code == 401 and st.session_state.token is not None:
        st.warning("Your session expired. Please log in again.")
        _logout()
        st.rerun()
    return resp


def _error_box(resp: httpx.Response):
    try:
        detail = resp.json().get("detail", resp.text)
    except Exception:
        detail = resp.text
    st.error(f"Error {resp.status_code}: {detail}")


# ---------------------------------------------------------------------------
# Voice helpers (browser-native TTS + local faster-whisper STT — both free)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _load_whisper_model():
    from faster_whisper import WhisperModel

    return WhisperModel("base", device="cpu", compute_type="int8")


def _transcribe(audio_bytes: bytes) -> str:
    import tempfile

    model = _load_whisper_model()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
        f.write(audio_bytes)
        f.flush()
        segments, _info = model.transcribe(f.name, language="en")
        return " ".join(seg.text.strip() for seg in segments).strip()


def _speak(text: str):
    if not text:
        return
    safe_text = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    components.html(
        f"""<script>
          window.speechSynthesis.cancel();
          window.speechSynthesis.speak(new SpeechSynthesisUtterance("{safe_text}"));
        </script>""",
        height=0,
    )


# ---------------------------------------------------------------------------
# View: Auth
# ---------------------------------------------------------------------------
def view_auth():
    _brand()
    tab_login, tab_register = st.tabs(["Log in", "Create account"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Log in", use_container_width=True)
        if submitted:
            resp = api("POST", "/auth/login", json={"email": email, "password": password})
            if resp is not None:
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state.token = data["access_token"]
                    st.session_state.email = data["email"]
                    st.session_state.display_name = data["display_name"]
                    st.session_state.page = "home"
                    st.rerun()
                else:
                    _error_box(resp)

    with tab_register:
        with st.form("register_form"):
            name = st.text_input("Your name", key="reg_name")
            email = st.text_input("Email", key="reg_email")
            password = st.text_input("Password (min 8 characters)", type="password", key="reg_password")
            submitted = st.form_submit_button("Create account", use_container_width=True)
        if submitted:
            resp = api("POST", "/auth/register", json={"email": email, "password": password, "display_name": name})
            if resp is not None:
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state.token = data["access_token"]
                    st.session_state.email = data["email"]
                    st.session_state.display_name = data["display_name"]
                    st.session_state.page = "home"
                    st.rerun()
                else:
                    _error_box(resp)


# ---------------------------------------------------------------------------
# View: Home / Dashboard
# ---------------------------------------------------------------------------
def view_home():
    _brand()
    st.markdown(f"Welcome back, **{st.session_state.display_name}**.")

    with st.expander("🎯 Start a new interview", expanded=(st.session_state.thread_id is None)):
        with st.form("setup_form"):
            company_name = st.text_input("Company name", placeholder="e.g. Google")
            job_description = st.text_area("Job description", height=160, placeholder="Paste the JD here...")
            resume_file = st.file_uploader("Upload your resume (PDF or DOCX)", type=["pdf", "docx"])
            submitted = st.form_submit_button("Start interview", use_container_width=True)

        if submitted:
            if not company_name or not job_description or not resume_file:
                st.warning("Please fill in the company name, job description, and upload a resume.")
            else:
                with st.spinner("Resume Analyzer -> Company Researcher -> Interviewer are preparing your interview..."):
                    files = {"resume": (resume_file.name, resume_file.getvalue(), resume_file.type)}
                    data = {"company_name": company_name, "job_description": job_description}
                    resp = api("POST", "/interview/start", data=data, files=files)
                if resp is not None:
                    if resp.status_code == 200:
                        payload = resp.json()
                        st.session_state.thread_id = payload["thread_id"]
                        st.session_state.chat = [("interviewer", payload["question"])]
                        st.session_state.complete = False
                        st.session_state.feedback = None
                        st.session_state.resume_analysis = None
                        st.session_state.page = "interview"
                        for w in payload.get("warnings", []):
                            st.info(f"Note: {w}")
                        st.rerun()
                    else:
                        _error_box(resp)

    st.divider()
    st.subheader("📚 Recent interviews")
    resp = api("GET", "/interviews")
    if resp is not None and resp.status_code == 200:
        interviews = resp.json()[:5]
        if not interviews:
            st.caption("No interviews yet — start one above.")
        for item in interviews:
            cols = st.columns([3, 2, 2, 1])
            cols[0].markdown(f"**{item['company_name']}**")
            cols[1].markdown(
                _verdict_badge(item["overall_verdict"] if item["status"] == "complete" else "In progress"),
                unsafe_allow_html=True,
            )
            cols[2].caption(item["created_at"][:10])
            if cols[3].button("View", key=f"view_{item['thread_id']}"):
                st.session_state.viewing_history_id = item["thread_id"]
                st.session_state.page = "history_detail"
                st.rerun()
        if interviews:
            if st.button("See all history →"):
                st.session_state.page = "history"
                st.rerun()


# ---------------------------------------------------------------------------
# View: Live interview
# ---------------------------------------------------------------------------
def view_interview():
    _brand()
    voice_mode = st.sidebar.toggle("🎙️ Voice mode", value=False)

    # Resume insights, fetched once, right after setup — this is the
    # previously-missing "how can I improve my resume" feedback.
    if st.session_state.resume_analysis is None:
        resp = api("GET", "/interview/resume-analysis", params={"thread_id": st.session_state.thread_id})
        if resp is not None and resp.status_code == 200:
            st.session_state.resume_analysis = resp.json()

    ra = st.session_state.resume_analysis
    if ra:
        with st.expander("📄 Resume Insights (from the Resume Analyzer agent)", expanded=False):
            match = ra.get("resume_jd_match", {})
            st.metric("Match score for this role", f"{match.get('match_score', 0)}/100")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**✅ Matched skills**")
                for s in match.get("matched_skills", []) or ["—"]:
                    st.markdown(f"- {s}")
            with c2:
                st.markdown("**⚠️ Missing skills for this JD**")
                for s in match.get("missing_skills", []) or ["—"]:
                    st.markdown(f"- {s}")
            st.markdown("**💡 How to improve this resume**")
            for s in match.get("improvement_suggestions", []) or ["No suggestions generated."]:
                st.markdown(f"- {s}")
            if match.get("resume_strengths"):
                st.markdown("**👍 Already strong**")
                for s in match.get("resume_strengths", []):
                    st.markdown(f"- {s}")

    for role, content in st.session_state.chat:
        with st.chat_message("assistant" if role == "interviewer" else "user"):
            st.write(content)

    current_question = st.session_state.chat[-1][1] if st.session_state.chat else None
    if voice_mode and current_question and st.session_state.last_spoken_question != current_question:
        _speak(current_question)
        st.session_state.last_spoken_question = current_question

    answer = None
    if voice_mode:
        st.caption("🎙️ Click to record your answer, click again to stop.")
        audio_bytes = audio_recorder(text="", icon_size="2x", key=f"rec_{len(st.session_state.chat)}")
        if audio_bytes:
            with st.spinner("Transcribing your answer..."):
                try:
                    transcript = _transcribe(audio_bytes)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Transcription failed: {e}")
                    transcript = ""
            if transcript:
                st.write(f"**You said:** {transcript}")
                if st.button("Submit this answer"):
                    answer = transcript
    else:
        answer = st.chat_input("Type your answer...")

    if answer:
        st.session_state.chat.append(("candidate", answer))
        with st.spinner("Interviewer is thinking..."):
            resp = api("POST", "/interview/answer", json={"thread_id": st.session_state.thread_id, "answer": answer})
        if resp is not None:
            if resp.status_code == 200:
                payload = resp.json()
                if payload["interview_complete"]:
                    st.session_state.complete = True
                    st.session_state.page = "results"
                else:
                    st.session_state.chat.append(("interviewer", payload["question"]))
                st.rerun()
            else:
                _error_box(resp)


# ---------------------------------------------------------------------------
# View: Results
# ---------------------------------------------------------------------------
def _render_feedback(fb: dict):
    col1, col2, col3 = st.columns(3)
    col1.metric("Communication", fb.get("communication_score", "—"))
    col2.metric("Technical", fb.get("technical_score", "—"))
    col3.metric("Culture Fit", fb.get("culture_fit_score", "—"))
    st.markdown(_verdict_badge(fb.get("overall_verdict", "")), unsafe_allow_html=True)
    st.write(fb.get("summary", ""))
    st.markdown("**Strengths**")
    for s in fb.get("strengths", []) or ["—"]:
        st.markdown(f"- {s}")
    st.markdown("**Areas to improve**")
    for a in fb.get("areas_to_improve", []) or ["—"]:
        st.markdown(f"- {a}")


def view_results():
    _brand()
    st.success("Interview complete! Here's your feedback report.")
    if st.session_state.feedback is None:
        resp = api("GET", "/interview/feedback", params={"thread_id": st.session_state.thread_id})
        if resp is not None and resp.status_code == 200:
            st.session_state.feedback = resp.json()["feedback"]
        elif resp is not None:
            _error_box(resp)

    if st.session_state.feedback:
        _render_feedback(st.session_state.feedback)

    c1, c2 = st.columns(2)
    if c1.button("Start a new interview", use_container_width=True):
        for k in ["thread_id", "chat", "complete", "feedback", "resume_analysis", "last_spoken_question"]:
            st.session_state[k] = _DEFAULTS[k]
        st.session_state.page = "home"
        st.rerun()
    if c2.button("View history", use_container_width=True):
        st.session_state.page = "history"
        st.rerun()


# ---------------------------------------------------------------------------
# View: History (list + detail)
# ---------------------------------------------------------------------------
def view_history():
    _brand()
    st.subheader("📚 Interview history")
    if st.button("← Back to dashboard"):
        st.session_state.page = "home"
        st.rerun()

    resp = api("GET", "/interviews")
    if resp is None or resp.status_code != 200:
        return
    interviews = resp.json()
    if not interviews:
        st.caption("No interviews yet.")
        return

    for item in interviews:
        st.markdown('<div class="aihr-card">', unsafe_allow_html=True)
        cols = st.columns([3, 2, 2, 1, 1])
        cols[0].markdown(
            f"**{item['company_name']}**  \n<small>{item['job_description_snippet']}</small>",
            unsafe_allow_html=True,
        )
        cols[1].markdown(
            _verdict_badge(item["overall_verdict"] if item["status"] == "complete" else "In progress"),
            unsafe_allow_html=True,
        )
        cols[2].caption(f"Match: {item['match_score']}/100 · {item['created_at'][:10]}")
        if cols[3].button("View", key=f"hview_{item['thread_id']}"):
            st.session_state.viewing_history_id = item["thread_id"]
            st.session_state.page = "history_detail"
            st.rerun()
        if cols[4].button("🗑️", key=f"hdel_{item['thread_id']}", help="Delete this interview permanently"):
            del_resp = api("DELETE", f"/interviews/{item['thread_id']}")
            if del_resp is not None and del_resp.status_code == 204:
                st.success("Deleted.")
                st.rerun()
            elif del_resp is not None:
                _error_box(del_resp)
        st.markdown("</div>", unsafe_allow_html=True)


def view_history_detail():
    _brand()
    thread_id = st.session_state.viewing_history_id
    if st.button("← Back to history"):
        st.session_state.page = "history"
        st.rerun()

    resp = api("GET", f"/interviews/{thread_id}")
    if resp is None:
        return
    if resp.status_code != 200:
        _error_box(resp)
        return
    detail = resp.json()

    st.subheader(f"{detail['company_name']} — {detail['status'].replace('_', ' ').title()}")

    match = detail.get("resume_jd_match", {})
    if match:
        with st.expander("📄 Resume Insights", expanded=False):
            st.metric("Match score", f"{match.get('match_score', 0)}/100")
            st.markdown("**Improvement suggestions**")
            for s in match.get("improvement_suggestions", []) or ["—"]:
                st.markdown(f"- {s}")

    if detail.get("final_feedback"):
        with st.expander("📊 Feedback report", expanded=True):
            _render_feedback(detail["final_feedback"])

    with st.expander("💬 Full transcript", expanded=False):
        for turn in detail.get("transcript", []):
            with st.chat_message("assistant" if turn["role"] == "interviewer" else "user"):
                st.write(turn["content"])

    if st.button("🗑️ Delete this interview permanently"):
        del_resp = api("DELETE", f"/interviews/{thread_id}")
        if del_resp is not None and del_resp.status_code == 204:
            st.success("Deleted.")
            st.session_state.page = "history"
            st.rerun()
        elif del_resp is not None:
            _error_box(del_resp)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if st.session_state.token is None:
    view_auth()
else:
    with st.sidebar:
        st.markdown(f"**{st.session_state.display_name}**")
        st.caption(st.session_state.email)
        if st.button("🏠 Dashboard", use_container_width=True):
            st.session_state.page = "home"
            st.rerun()
        if st.button("📚 History", use_container_width=True):
            st.session_state.page = "history"
            st.rerun()
        if st.button("🚪 Log out", use_container_width=True):
            _logout()
            st.rerun()

    page = st.session_state.page
    if page == "interview" and st.session_state.thread_id:
        view_interview()
    elif page == "results":
        view_results()
    elif page == "history":
        view_history()
    elif page == "history_detail" and st.session_state.viewing_history_id:
        view_history_detail()
    else:
        view_home()
