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
 
**4 agents total** — 1 Supervisor (orchestrator) + 3 worker agents (Resume
Analyzer, Company Researcher, Interviewer). Full breakdown in
[The agents](#-the-agents--4-total) below.
 
---
 
## ✨ What's in this version
 
- 👤 **Real accounts** — register/login, JWT-based sessions, passwords hashed with bcrypt
- 📚 **Interview history** — every interview is saved per-account; browse, reopen, or permanently delete any of them
- 📄 **Resume insights, finally visible** — match score, matched/missing skills, and concrete "how to improve this resume for this job" suggestions
- 🔒 **Ownership enforcement** — one user can never read or delete another user's interview, even by guessing a thread ID
- 🗑️ **Real deletion** — removes both the history entry and the underlying interview data, not just a hidden flag
- 🎙️ **Voice mode** — interviewer speaks questions aloud, you answer by talking
- 🧭 **Genuine multi-agent routing** — a Supervisor agent makes runtime decisions with real retry loops and true human-in-the-loop interrupts
---
 
## 🏗️ Full system architecture
 
Everything below is a single running system: the browser talks only to
FastAPI, FastAPI is the only thing that talks to the LLM/search/vector-DB/
databases, and the LangGraph engine is the orchestration core sitting in
the middle of it all.
 
```mermaid
flowchart TB
    subgraph CLIENT["🖥️ CLIENT — Streamlit"]
        direction LR
        AUTH_UI["Login / Register"]
        DASH_UI["Dashboard"]
        CHAT_UI["Live Interview<br/>(chat + voice)"]
        HIST_UI["History + Delete"]
        TTS["🔊 Browser speechSynthesis<br/>(TTS, client-side, free)"]
    end
 
    subgraph API["⚙️ API LAYER — FastAPI"]
        direction LR
        AUTHR["/auth/register<br/>/auth/login"]
        INTV["/interview/start<br/>/interview/answer<br/>/interview/feedback<br/>/interview/resume-analysis"]
        HISTR["/interviews (list)<br/>/interviews/{id} (get, delete)"]
        MW["Middleware:<br/>JWT auth · rate limit · CORS<br/>file validation · sanitization"]
    end
 
    subgraph ORCH["🧠 ORCHESTRATION — LangGraph"]
        direction TB
        SUPV{{"🧭 Supervisor<br/>runtime routing + retry loops"}}
        RA2["📄 Resume Analyzer"]
        CR2["🔍 Company Researcher"]
        IP2["📝 Interviewer Planner"]
        AQ2["🎙️ Ask Question<br/>(interrupt)"]
        FB2["📊 Feedback Generator"]
        SUPV --> RA2 & CR2 & IP2 & AQ2 & FB2
        RA2 & CR2 & IP2 & AQ2 --> SUPV
    end
 
    subgraph DATA["💾 PERSISTENCE"]
        direction LR
        SQLITE_CKPT[("SqliteSaver<br/>(WAL mode)<br/>full interview state")]
        SQLITE_APP[("app.db (WAL mode)<br/>users + interview index")]
        WEAVIATE_DB[("Weaviate<br/>company research cache")]
    end
 
    subgraph EXTERNAL["☁️ EXTERNAL SERVICES — all permanently free"]
        direction LR
        GROQ_SVC["Groq<br/>Llama 3.3 70B<br/>(primary LLM)"]
        TAVILY_SVC["Tavily<br/>agent-native search"]
        WHISPER_SVC["faster-whisper<br/>(local, self-hosted STT)"]
    end
 
    AUTH_UI -->|"POST credentials"| AUTHR
    DASH_UI -->|"company + JD + resume"| INTV
    CHAT_UI -->|"answer (text/voice)"| INTV
    HIST_UI -->|"list / get / delete"| HISTR
    CHAT_UI -.->|"question text"| TTS
    CHAT_UI -.->|"recorded audio"| WHISPER_SVC
 
    AUTHR --> MW --> SQLITE_APP
    INTV --> MW --> ORCH
    HISTR --> MW --> SQLITE_APP
    HISTR -.->|"read full state for detail view"| SQLITE_CKPT
 
    ORCH <-->|"checkpoint every step"| SQLITE_CKPT
    RA2 & CR2 & IP2 <-->|"LLM calls via LiteLLM"| GROQ_SVC
    CR2 <--> TAVILY_SVC
    CR2 <-->|"cache lookup/write"| WEAVIATE_DB
    INTV -->|"index row on start/complete"| SQLITE_APP
 
    classDef client fill:#7c3aed,color:#fff,stroke:#5b21b6,stroke-width:2px
    classDef api fill:#2563eb,color:#fff,stroke:#1d4ed8,stroke-width:2px
    classDef orch fill:#0f766e,color:#fff,stroke:#115e59,stroke-width:2px
    classDef data fill:#b45309,color:#fff,stroke:#92400e,stroke-width:2px
    classDef ext fill:#166534,color:#fff,stroke:#14532d,stroke-width:2px
 
    class AUTH_UI,DASH_UI,CHAT_UI,HIST_UI,TTS client
    class AUTHR,INTV,HISTR,MW api
    class SUPV,RA2,CR2,IP2,AQ2,FB2 orch
    class SQLITE_CKPT,SQLITE_APP,WEAVIATE_DB data
    class GROQ_SVC,TAVILY_SVC,WHISPER_SVC ext
```
 
---
 
## 🧭 Supervisor routing — the multi-agent core, in detail
 
This is the part that makes it a genuine multi-agent *system* rather than
a fixed pipeline: the Supervisor is a real node that every worker agent
reports back to, and it decides where execution goes next by inspecting
live state at runtime — including sending execution back to a node that
already ran.
 
```mermaid
flowchart TD
    START([" 🚀 Interview Started "]) --> SUP{{"🧭 SUPERVISOR<br/>━━━━━━━━━━━━━━━<br/>inspects live state,<br/>decides next step<br/>at runtime"}}
 
    SUP ==>|"① stage: start"| RA["📄 RESUME ANALYZER<br/>━━━━━━━━━━━━━━━<br/>• parse PDF/DOCX<br/>• extract skills, projects<br/>• match against JD<br/>• generate improvement tips"]
    SUP ==>|"② stage: resume_analyzed<br/>(quality check passed)"| CR["🔍 COMPANY RESEARCHER<br/>━━━━━━━━━━━━━━━<br/>• Tavily search (3 queries)<br/>• check Weaviate cache first<br/>• synthesize culture/style/<br/>&nbsp;&nbsp;commonly-reported questions"]
    SUP ==>|"③ stage: researched<br/>(signal check passed)"| IP["📝 INTERVIEWER PLANNER<br/>━━━━━━━━━━━━━━━<br/>• builds 8-10 question plan<br/>• opener → behavioral →<br/>&nbsp;&nbsp;technical → culture-fit → closing<br/>• grounded in resume + company"]
    SUP ==>|"④ next question"| AQ["🎙️ ASK QUESTION<br/>━━━━━━━━━━━━━━━<br/>⏸ interrupt() — TRUE<br/>human-in-the-loop pause<br/>(voice or text, any delay)"]
    SUP ==>|"⑤ plan exhausted"| FB["📊 FEEDBACK GENERATOR<br/>━━━━━━━━━━━━━━━<br/>• strengths / gaps<br/>• scores × 3 dimensions<br/>• overall verdict"]
    SUP ==>|"⑥ done"| FINISH([" ✅ Feedback Ready "])
 
    RA -.->|"report back"| SUP
    CR -.->|"report back"| SUP
    IP -.->|"report back"| SUP
 
    SUP -.->|"⟲ RETRY LOOP<br/>low-quality result<br/>(capped: 1 retry)"| RA
    SUP -.->|"⟲ RETRY LOOP<br/>thin research signal<br/>(capped: 1 retry)"| CR
 
    AQ ==> RECORD["✍️ RECORD ANSWER<br/>logs Q&A to transcript"]
    RECORD -.->|"report back"| SUP
    SUP -.->|"⟲ FOLLOW-UP LOOP<br/>real LLM judgment call:<br/>vague answer detected<br/>(capped: 1 per question)"| AQ
 
    FB ==> FINISH
 
    classDef supervisor fill:#6d28d9,color:#fff,stroke:#4c1d95,stroke-width:3px,font-weight:bold
    classDef agent fill:#1e40af,color:#fff,stroke:#1e3a8a,stroke-width:2px
    classDef human fill:#b45309,color:#fff,stroke:#78350f,stroke-width:3px,font-weight:bold
    classDef terminal fill:#166534,color:#fff,stroke:#14532d,stroke-width:2px,font-weight:bold
 
    class SUP supervisor
    class RA,CR,IP,FB,RECORD agent
    class AQ human
    class START,FINISH terminal
```
 
---
 
## 🔐 Accounts + ownership model
 
```mermaid
flowchart LR
    subgraph Auth["🔑 Account layer"]
        direction TB
        U[("users table<br/>bcrypt password hash")]
        JWT["JWT access token<br/>signed, 7-day expiry"]
        U -->|login/register| JWT
    end
 
    subgraph Data["🗂️ Per-interview data — two stores"]
        direction TB
        IDX[("interviews table<br/>user_id, company,<br/>verdict, timestamps<br/>— fast history index")]
        CKPT[("LangGraph SqliteSaver<br/>full transcript, resume<br/>analysis, company research,<br/>feedback")]
    end
 
    JWT -->|"every request:<br/>Authorization: Bearer"| CHECK{{"🛡️ Ownership check<br/>interviews.user_id ==<br/>requesting user?"}}
    CHECK ==>|"✅ yes"| IDX
    CHECK ==>|"✅ yes"| CKPT
    CHECK -.->|"❌ no"| DENY["🚫 404 Not Found<br/>(not 403 — existence<br/>itself isn't leaked)"]
 
    classDef store fill:#1e40af,color:#fff,stroke:#1e3a8a,stroke-width:2px
    classDef check fill:#b45309,color:#fff,stroke:#78350f,stroke-width:2px
    classDef deny fill:#991b1b,color:#fff,stroke:#7f1d1d,stroke-width:2px
    class U,JWT,IDX,CKPT store
    class CHECK check
    class DENY deny
```
 
---
 
## 🔄 The human-in-the-loop turn, in detail
 
```mermaid
sequenceDiagram
    actor You
    participant UI as Streamlit (voice or text)
    participant API as FastAPI (JWT-protected)
    participant Graph as LangGraph + SqliteSaver
    participant Groq as Groq LLM
 
    You->>UI: Log in / register
    UI->>API: POST /auth/login
    API-->>UI: JWT access token
 
    You->>UI: Company, JD, resume
    UI->>API: POST /interview/start (Bearer token)
    API->>Graph: invoke(initial_state, thread_id)
    Graph->>Groq: resume_analyzer prompt
    Groq-->>Graph: skills, match score, improvement tips
    Graph->>Groq: company_researcher synthesis prompt
    Groq-->>Graph: culture, interview style
    Graph->>Groq: interviewer_planner prompt
    Groq-->>Graph: 8-10 question plan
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
        Graph->>Groq: evaluate_answer (follow-up? move on?)
        Groq-->>Graph: decision
        Graph-->>API: next question OR final state
        API-->>UI: { question } or { interview_complete: true }
    end
 
    Graph->>Groq: feedback_generator prompt
    Groq-->>Graph: strengths, gaps, scores, verdict
    API-->>UI: feedback report
    UI-->>You: 📊 shows results, saved to history
```
 
---
 
## 🧰 Tech stack
 
Every component is **permanently free** — no credit card, no trial expiration.
 
| Layer | Technology | Role |
|---|---|---|
| Agent orchestration | **LangGraph** | Supervisor pattern, conditional edges, real cycles, `interrupt()` |
| LLM inference | **Groq** (Llama 3.3 70B) | Free tier, no credit card, ultra-fast LPU inference — the only LLM this deployment uses |
| LLM abstraction | **LiteLLM** | `call_llm()` wrapper with retry logic; supports swapping in Gemini/Anthropic later with zero code changes if you ever want a fallback provider, but none is required |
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
 
> **Note on `.env`:** `LLM_FALLBACK_PROVIDER` defaults to `gemini` in
> `.env.example`, but this is purely optional — if you leave
> `GEMINI_API_KEY` blank (the default), the app runs entirely on Groq and
> never touches Gemini. Fallback only activates if Groq itself fails after
> retries, and even then only if you've actually supplied a Gemini key. No
> Gemini account is required to run this project.
 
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
 
**Get your free keys (only these two, plus a generated secret):**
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
 
## 🤖 The agents — 4 total
 
| # | Agent | File | Role |
|---|---|---|---|
| 0 | **Supervisor** | `app/agents/supervisor.py` | Orchestrator. Routes between the 3 worker agents below by inspecting live state at runtime — retries a low-quality result, decides follow-up vs. next-question vs. conclude during the live interview. Not a fixed sequence; a real routing decision every step. |
| 1 | **Resume Analyzer** | `app/agents/resume_analyzer.py` | Parses the resume, matches it against the job description, and produces concrete improvement suggestions. |
| 2 | **Company Researcher** | `app/agents/company_researcher.py` | Searches Tavily for how the company actually interviews, cached in Weaviate, synthesized into a structured brief. |
| 3 | **Interviewer** | `app/agents/interviewer.py` | Builds the question plan, asks questions (with a true human-in-the-loop pause), evaluates each answer, and writes the final feedback report. |
 
All 4 are wired together in `app/agents/graph.py` as a single LangGraph
`StateGraph` with conditional edges — see the architecture diagrams above
for exactly how they hand off to each other.
 
---
 
## 📁 Project structure
 
```
ai-hr/
│
├── app/                          Backend — FastAPI + the 4-agent system
│   ├── main.py                    All API routes: auth, interview session, history, delete
│   ├── config.py                   Settings — LLM keys, JWT, DB, loaded from .env
│   ├── db.py                        SQLAlchemy models: User, InterviewRecord + ownership check
│   ├── auth.py                       bcrypt password hashing, JWT issue/verify
│   ├── security.py                    File validation, input sanitization, password policy
│   ├── logging_config.py               Structured JSON logging
│   │
│   ├── agents/                      ★ The multi-agent system (4 agents, see table above)
│   │   ├── supervisor.py             Agent 0 — orchestrator, routing + retry logic
│   │   ├── resume_analyzer.py         Agent 1 — resume parsing + JD match
│   │   ├── company_researcher.py       Agent 2 — Tavily search + Weaviate cache
│   │   ├── interviewer.py               Agent 3 — planner, ask, evaluate, feedback
│   │   ├── graph.py                      LangGraph wiring: nodes, conditional edges, checkpointer
│   │   ├── state.py                       Shared state schema passed between agents
│   │   └── llm.py                          Provider-agnostic LLM call, retry + fallback
│   │
│   ├── services/                    External integrations used by the agents
│   │   ├── resume_parser.py          PDF/DOCX → plain text
│   │   ├── tavily_search.py           Company research search
│   │   └── vector_store.py             Weaviate read/write/cache
│   │
│   └── models/
│       └── schemas.py                Pydantic request/response models
│
├── frontend/
│   └── streamlit_app.py           UI — login, dashboard, live interview (+ voice), history
│
├── tests/                         13 tests — core, supervisor graph, retry loop, accounts
│   ├── test_core.py
│   ├── test_supervisor_graph.py
│   ├── test_supervisor_retry_loop.py
│   └── test_accounts.py
│
├── data/                          SQLite files live here (gitignored, created at runtime)
│
├── Dockerfile                    Backend container (single worker — see Production notes)
├── docker-compose.yml             Backend + Weaviate + frontend, wired together
├── requirements.txt                Python dependencies
├── .env.example                     Copy to `.env` and fill in your free API keys
├── .gitignore
└── README.md                          This file
```
 
---
 
## 📄 License
 
MIT — use it, fork it, adapt it.
