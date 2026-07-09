# 🧑‍💼 AI HR — Multi-Agent Interview Coach

A real multi-agent system — supervisor-routed, not a fixed pipeline — that
interviews you the way an actual company interviewer would. Give it a
**company name**, your **resume**, and a **job description**; it researches
the company, analyzes your resume against the role (and tells you exactly
how to improve it), plans a realistic question set, conducts a live
interview with real follow-ups (by voice or text), and gives you a
structured feedback report — all saved to **your account**, with full
history you can revisit or delete.

Tested end-to-end — 13/13 tests pass, covering auth, ownership/isolation,
retry loops, real interrupts, resume insights, and deletion. See `tests/`.

---

## ✨ What's in this version

- 👤 **Real accounts** — register/login, JWT-based sessions, passwords hashed with bcrypt
- 📚 **Interview history** — every interview is saved per-account; browse, reopen, or permanently delete any of them
- 📄 **Resume insights, finally visible** — match score, matched/missing skills, and concrete "how to improve this resume for this job" suggestions — computed by the Resume Analyzer agent on every run, now actually shown in the UI (previously computed but never surfaced)
- 🔒 **Ownership enforcement** — one user can never read or delete another user's interview, even by guessing a thread ID (returns 404, not 403 — existence itself isn't leaked)
- 🗑️ **Real deletion** — removes both the history entry and the underlying interview data (LangGraph checkpoint), not just a hidden flag
- 🎙️ **Voice mode** — interviewer speaks questions aloud, you answer by talking
- 🧭 **Genuine multi-agent routing** — a Supervisor agent makes runtime decisions with real retry loops and true human-in-the-loop interrupts

---

## 🏗️ Architecture

```mermaid
flowchart TD
    START([Start]) --> SUP{{"🧭 Supervisor<br/>routes by inspecting<br/>live state"}}

    SUP -->|"stage: start"| RA["📄 Resume Analyzer<br/>parse + match vs JD<br/>+ improvement suggestions"]
    SUP -->|"stage: resume_analyzed<br/>(good quality)"| CR["🔍 Company Researcher<br/>Tavily search + Weaviate cache"]
    SUP -->|"stage: researched<br/>(good signal)"| IP["📝 Interviewer Planner<br/>builds question plan"]
    SUP -->|"stage: planned /<br/>next question"| AQ["🎙️ Ask Question<br/>(interrupt — human-in-the-loop)"]
    SUP -->|"plan exhausted"| FB["📊 Feedback Generator"]
    SUP -->|"done"| FINISH([Done])

    RA -->|report back| SUP
    CR -->|report back| SUP
    IP -->|report back| SUP

    SUP -.->|"⟲ retry: low-quality result<br/>(capped at 1)"| RA
    SUP -.->|"⟲ retry: thin research<br/>(capped at 1)"| CR

    AQ --> RECORD["✍️ Record Answer"]
    RECORD -->|report back| SUP
    SUP -.->|"⟲ follow-up needed<br/>(capped at 1 per question)"| AQ

    FB --> FINISH

    classDef supervisor fill:#6d28d9,color:#fff,stroke:#4c1d95,stroke-width:2px
    classDef agent fill:#1e40af,color:#fff,stroke:#1e3a8a,stroke-width:1px
    classDef human fill:#b45309,color:#fff,stroke:#78350f,stroke-width:2px
    classDef terminal fill:#166534,color:#fff,stroke:#14532d,stroke-width:1px

    class SUP supervisor
    class RA,CR,IP,FB,RECORD agent
    class AQ human
    class START,FINISH terminal
```

### 🔐 Accounts + ownership model

```mermaid
flowchart LR
    subgraph Auth["Account layer"]
        U["users table<br/>(bcrypt password hash)"]
        JWT["JWT access token<br/>(signed, 7-day expiry)"]
    end

    subgraph Data["Per-interview data, two stores"]
        IDX["interviews table<br/>(user_id, company, verdict,<br/>timestamps — fast history index)"]
        CKPT["LangGraph SqliteSaver<br/>(full transcript, resume analysis,<br/>company research, feedback)"]
    end

    U -->|login| JWT
    JWT -->|every request| CHECK{{"Ownership check:<br/>does interviews.user_id<br/>== requesting user?"}}
    CHECK -->|yes| IDX
    CHECK -->|yes| CKPT
    CHECK -->|no| DENY["404 — not 403,<br/>existence not leaked"]

    classDef store fill:#1e40af,color:#fff
    classDef check fill:#b45309,color:#fff
    classDef deny fill:#991b1b,color:#fff
    class U,JWT,IDX,CKPT store
    class CHECK check
    class DENY deny
```

### 🔄 The human-in-the-loop turn, in detail

```mermaid
sequenceDiagram
    actor You
    participant UI as Streamlit (voice or text)
    participant API as FastAPI (JWT-protected)
    participant Graph as LangGraph + SqliteSaver

    You->>UI: Log in / register
    UI->>API: POST /auth/login
    API-->>UI: JWT access token

    You->>UI: Company, JD, resume
    UI->>API: POST /interview/start (Bearer token)
    API->>Graph: invoke(initial_state, thread_id)
    Note over Graph: supervisor → resume_analyzer → supervisor<br/>→ company_researcher → supervisor<br/>→ interviewer_planner → supervisor → ask_question
    Graph->>Graph: interrupt() — graph pauses, state persisted to disk
    API->>API: index row created in interviews table (owner = You)
    Graph-->>API: paused, question ready
    API-->>UI: { thread_id, question }
    UI->>API: GET /interview/resume-analysis
    API-->>UI: match score + improvement suggestions
    UI-->>You: 🔊 speaks question (voice mode) + shows resume insights

    loop Until interview_complete
        You->>UI: answer (typed or spoken)
        UI->>API: POST /interview/answer
        API->>API: verify You own this thread_id
        API->>Graph: invoke(Command(resume=answer), thread_id)
        Note over Graph: record_answer → supervisor decides:<br/>follow-up? next question? conclude?
        Graph-->>API: next question OR final state
        API-->>UI: { question } or { interview_complete: true }
    end

    API-->>UI: feedback report
    UI-->>You: 📊 shows results, saved to history
```

---

## 🧰 Tech stack

Every component is **permanently free** — no credit card, no trial expiration.

| Layer | Technology | Role |
|---|---|---|
| Agent orchestration | **LangGraph** | Supervisor pattern, conditional edges, real cycles, `interrupt()` |
| LLM inference | **Groq** (Llama 3.3 70B) → **Gemini 2.0 Flash** fallback | Free tiers, automatic failover |
| LLM abstraction | **LiteLLM** | One `call_llm()` across providers |
| Web search | **Tavily** | Agent-native search, free tier |
| Vector database | **Weaviate** (self-hosted) | Apache-2.0 — caches company research |
| Checkpointing | **LangGraph SqliteSaver** (WAL mode) | Persists interrupted sessions |
| Accounts + history | **SQLAlchemy + SQLite** (WAL mode) | Users, password hashes, interview index |
| Auth | **bcrypt + JWT** (python-jose) | Per-user sessions, no shared secret |
| Resume parsing | **pdfplumber**, **python-docx** | Local, no API cost |
| Speech-to-text | **faster-whisper** (self-hosted) | Free, local, no per-request cost |
| Text-to-speech | Browser-native `speechSynthesis` | Zero cost, built into the browser |
| Backend | **FastAPI** | Async, typed |
| Frontend | **Streamlit** | Auth + dashboard + chat + voice UI |
| Rate limiting | **slowapi** | Per-IP throttling |
| Logging | **structlog** | Structured, PII-safe |

---

## 🚀 Quick start

### Docker (recommended)
```bash
cp .env.example .env
# fill in GROQ_API_KEY, TAVILY_API_KEY, JWT_SECRET_KEY
docker compose up --build
```
Open **http://localhost:8501**, create an account, and go.

### Local (no Docker)
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in your keys

# Terminal 1
uvicorn app.main:app --reload --port 8000

# Terminal 2
export API_BASE_URL=http://localhost:8000
streamlit run frontend/streamlit_app.py
```

**Get your free keys:**
- Groq: https://console.groq.com/keys
- Tavily: https://app.tavily.com
- Generate `JWT_SECRET_KEY`: `python -c "import secrets; print(secrets.token_urlsafe(32))"`

---

## 🔒 Security — what changed and why

The previous version used one shared static API key for every request —
structurally flawed for a multi-user product: a single leak exposed every
user's interviews, and there was no way to tell whose request was whose.
This version replaces that entirely:

- **Per-user auth**: bcrypt-hashed passwords, JWT session tokens (7-day
  expiry), no shared secret anywhere
- **Ownership enforcement on every interview-scoped endpoint**: verified
  against the `interviews` index table before touching any thread_id —
  covered by `tests/test_accounts.py::test_history_list_and_detail_and_ownership`,
  which asserts a second account gets a 404 (not a 403 — so existence
  itself isn't leaked) trying to read or delete another user's interview
- **Login/register use identical error messages** for "no such user" vs.
  "wrong password" — distinguishing them would let an attacker enumerate
  registered emails
- **Startup warns loudly** (not silently) if `JWT_SECRET_KEY` is still the
  placeholder default — every token would be forgeable otherwise
- **Real deletion**: removes both the history index row and the
  underlying LangGraph checkpoint — no orphaned resume text or transcripts
  left behind after a user asks to delete their data
- **File validation**: content-type allowlist + magic-byte check + size cap
- **Prompt-injection resistance**: resume/JD/answers are explicitly framed
  as DATA in every agent prompt, never instructions; obvious injection
  patterns are stripped before reaching the LLM
- **Bounded retry loops**: the Supervisor's retries are hard-capped, so a
  persistently low-quality result can never spin the graph forever or run
  away on LLM cost
- **Per-IP rate limiting**, explicit **CORS allowlist**, **no PII in
  logs** (resumes logged only as a SHA-256 fingerprint)
- **WAL mode** on both SQLite databases — safer concurrent read/write
  behavior than SQLite's default locking under concurrent requests

---

## 🏭 Production notes

- **Single worker by design**: the Dockerfile runs `--workers 1`. SQLite
  (both the checkpoint DB and the accounts DB) doesn't safely support
  concurrent writers across separate processes. For multi-process/
  multi-replica scaling: swap `SqliteSaver` → `PostgresSaver`
  (`langgraph-checkpoint-postgres`) and `DATABASE_URL` → a Postgres
  connection string (both free/open-source) — see `app/agents/graph.py`
  and `app/config.py`, both one-line swaps. Only then raise `--workers`
  or replica count.
- **JWT tokens live in `st.session_state`** (memory, per browser tab) —
  never written to browser storage. Logging out or closing the tab ends
  the session; there's no "remember me" persistence by design.
- **Observability**: structured JSON logs are ready for any aggregator.
  For agent-level tracing, wire self-hosted **Langfuse** (open-source,
  free) around `call_llm()` in `app/agents/llm.py`.

---

## 🧪 Testing

```bash
pytest tests/ -v
```
13 tests, all mocked at the LLM/search layer — no API keys or network
needed. Covers: file parsing, sanitization, the real interrupt/resume
flow, supervisor retry loops, registration/login, password validation,
resume-analysis exposure, history listing, cross-user ownership
enforcement, and deletion.

---

## 📁 Project structure

```
app/
  main.py                    FastAPI app: auth, interview session API, history, delete
  config.py                   Settings (JWT, DB, LLM, search — loaded from .env)
  db.py                        SQLAlchemy models: User, InterviewRecord, ownership helper
  auth.py                       bcrypt hashing, JWT issuance/verification
  security.py                    File validation, sanitization, email/password checks
  logging_config.py               Structured logging
  agents/
    state.py                      Shared graph state
    llm.py                         Provider-agnostic LLM call w/ retry + fallback
    supervisor.py                   Orchestrator: quality gates + judgment calls
    resume_analyzer.py               Agent: parsing, JD match, improvement suggestions
    company_researcher.py             Agent: Tavily search + Weaviate cache
    interviewer.py                     Agent: planner, ask, evaluate, feedback
    graph.py                            LangGraph wiring: conditional edges, checkpointer
  services/
    resume_parser.py             PDF/DOCX extraction
    tavily_search.py              Web search
    vector_store.py                Weaviate cache
  models/schemas.py            API request/response models
frontend/streamlit_app.py    Auth + dashboard + interview + history UI
tests/                         13 tests: core, supervisor graph, retry loop, accounts
Dockerfile / docker-compose.yml
```

---

## 📄 License

MIT — use it, fork it, adapt it.
