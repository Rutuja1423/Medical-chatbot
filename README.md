# 🏥 MediBook AI – Hospital Reception Desk & Staff Portal

An Agentic AI medical appointment booking system built with **Python**, **Streamlit**, **LangChain (`langchain-classic`: `create_tool_calling_agent` + `AgentExecutor`)**, **Google Gemini (`gemini-3.8-flash`) / OpenAI (`gpt-4o-mini`)**, and **SQLite3** (plus an optional **FastAPI** backend).

> **Important Distinction:** This repository is a **tested portfolio prototype**, not a certified production healthcare system. It handles appointment reception and scheduling only — never diagnoses, prescriptions, treatment advice, or lab report interpretation.

---

## 1. Overview & Architecture

```mermaid
flowchart TD
    P["Patient"] --> PD["Patient Reception Desk (app.py)"]
    S["Hospital Staff"] --> SL["Staff Portal Login & Dashboard (admin_dashboard.py)"]
    PD --> AG["LangChain AgentExecutor (agent.py)"]
    API["FastAPI REST API (api.py)"] --> AG
    AG --> LLM["Google Gemini gemini-3.8-flash / OpenAI gpt-4o-mini"]
    AG --> T["6 Database-Backed Tools (tools.py)"]
    T --> V["Validation Layer (validation.py)"]
    T --> DB["SQLite3 Layer (database.py)"]
    SL --> DB
    DB --> F[("hospital.db: doctors, appointments, audit_logs")]
```

### Patient-Facing Reception Desk
- Clean white/teal/navy healthcare SaaS layout with a compact top navbar (`MediBook AI`, `Clinic schedule live`, `🔒 Staff portal`).
- Two-column desktop layout (responsive on mobile):
  - **Left (~60%):** AI Patient Reception Desk with safety banner, right-aligned patient bubbles, left-aligned AI bubbles, scrollable history, quick-prompt buttons, embedded `Send` composer, and emergency **112** guidance.
  - **Right (~40%):** Live **Doctor Directory** (`"Find the right care team."`) loaded directly from SQLite with specialty filter, avatar monograms, designations, years of experience, descriptions, live open slot chips, and **`Choose a slot`** selection wired directly into the agent conversation.

### Staff Portal Login & Operations Dashboard
- Split-panel login card (dark navy left summary + white right passcode card with constant-time PBKDF2-SHA256 verification).
- No appointment data is loaded or rendered prior to authentication.
- After sign-in, staff share the **exact same `hospital.db`** as the patient desk:
  - **Global filters:** Date, Doctor, Specialization, Appointment Status (updating KPIs, charts, and tables live).
  - **KPI cards:** Total appointments, Today's appointments, Upcoming, Cancelled, Doctors, Available slots.
  - **Appointments:** Searchable/filterable table (phone numbers masked/hidden) with **View**, **Cancel**, and **Reschedule** actions.
  - **Doctors:** Add, edit (name, specialization, designation, experience, description), and activate/deactivate doctors.
  - **Slots:** Add, edit unbooked slots, block/reopen slots, and view booked capacity (engine-protected so confirmed bookings cannot be overwritten accidentally).
  - **Audit History:** Privacy-safe event log of bookings, cancellations, reschedules, doctor edits, and slot changes.

## 2. Agentic AI Backend & Gemini Fix

Uses `create_tool_calling_agent` + `AgentExecutor` (`temperature=0`, `handle_parsing_errors=True`) with **6 SQLite-backed tools**:

1. `list_doctors` — search active doctors by specialty or name.
2. `get_available_slots` — retrieve live future open slots directly from SQLite.
3. `book_appointment` — validate and atomically book a slot (`BEGIN IMMEDIATE`).
4. `cancel_appointment` — verify registered phone, cancel, and restore slot.
5. `check_appointment_status` — verify registered phone before returning booking details.
6. `reschedule_appointment` — verify registered phone and atomically swap old/new slots.

### Gemini Issues Fixed
- **Retired model identifier:** Replaced shut-down `gemini-2.0-flash` with current GA **`gemini-3.8-flash`**, plus automatic detection/fallback for retired Gemini models and provider/model mismatches (e.g., `LLM_PROVIDER=google` paired with leftover `MODEL_NAME=gpt-4o-mini`).
- **API key alias:** Supports both `GOOGLE_API_KEY` and `GEMINI_API_KEY`.
- **Content-block output parsing:** Added `extract_text_output()` in `agent.py` because `langchain-google-genai` 4.x may return `AIMessage.content` / `AgentExecutor` output as a list of content blocks (`[{"type": "text", "text": "..."}]`) instead of a plain string.
- **Friendly error mapping:** Added clear patient-safe handling for retired/404 model names, quota/429 rate limits, invalid API keys (401/403), timeouts, and output parsing exceptions (while logging securely with automatic key/phone redaction).

## 3. Project Structure

```text
medical-agent/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── config.py
├── logger_config.py
├── validation.py
├── database.py
├── tools.py
├── agent.py
├── admin_dashboard.py
├── app.py
├── api.py
├── tests/
│   ├── test_database.py
│   ├── test_tools.py
│   ├── test_validation.py
│   └── test_booking_workflow.py
└── .streamlit/
    └── config.toml
```

## 4. Local Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set:

```env
LLM_PROVIDER=google
MODEL_NAME=gemini-3.8-flash
GOOGLE_API_KEY=your_real_gemini_api_key
DATABASE_PATH=hospital.db
STAFF_PASSCODE=your_chosen_staff_passcode
```

*(Never commit `.env` or `hospital.db` to GitHub. Prefer `STAFF_PASSCODE_HASH` in shared environments.)*

Initialize the database and run:

```powershell
python database.py
streamlit run app.py
```

Optional FastAPI backend:

```powershell
uvicorn api:app --reload
```

Run automated tests (no paid API key required):

```powershell
pytest -v
```

## 5. Streamlit Community Cloud Deployment

1. Connect `https://github.com/Rutuja1423/Medical-chatbot` (branch `main`, main file `app.py`).
2. Add your secrets in **Settings → Secrets**:

```toml
LLM_PROVIDER = "google"
MODEL_NAME = "gemini-3.8-flash"
GOOGLE_API_KEY = "your-real-gemini-api-key"
DATABASE_PATH = "hospital.db"
STAFF_PASSCODE = "use-a-strong-passcode"
```

> **Persistence Warning:** Local SQLite (`hospital.db`) on Streamlit Community Cloud is **ephemeral** and not guaranteed to survive restarts, sleep cycles, or redeployments. For persistent production storage, migrate `database.py` to a managed **PostgreSQL** service (e.g., Neon, Supabase, or AWS RDS) with connection pooling.

## 6. Security Limitations (Prototype vs Production)

- **Single shared passcode** for demo staff portal access — real hospital deployments require SSO/OAuth2, MFA, and per-user RBAC.
- **No HIPAA / DISHA / DPDP Act compliance** certification, WAF, or rate limiting.
- **Phone verification** protects booking lookup/changes in the prototype; production requires SMS/WhatsApp OTP and encryption at rest.
- Full patient phone numbers are never shown in the staff dashboard or written to logs/audit entries.
