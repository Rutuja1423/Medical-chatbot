# 🏥 MediBook AI – Smart Appointment Assistant

An Agentic AI hospital receptionist chatbot built with **Python**, **LangChain (`langchain-classic`: `create_tool_calling_agent` + `AgentExecutor`)**, **OpenAI GPT-4o-mini / Google Gemini**, **SQLite3**, **Streamlit**, and **FastAPI**.

> **Important Distinction:** This repository is a **tested portfolio prototype**, not a certified production clinical/healthcare system. It performs hospital appointment management only and never provides medical advice, diagnoses, prescriptions, or treatment recommendations.

---

## 1. Project Overview

**MediBook AI** simulates an intelligent hospital front-desk receptionist that understands natural-language patient requests, searches doctors by specialty, retrieves live appointment availability from SQLite, collects missing patient details across turns, confirms before making changes, books/reschedules/cancels appointments atomically, and checks booking status with phone verification.

## 2. Features

- **Real LangChain Tool-Calling Agent** (`create_tool_calling_agent` + `AgentExecutor` with `temperature=0`)
- **Five Database-Backed Tools:**
  - `list_doctors_and_slots`
  - `book_slot`
  - `cancel_booking`
  - `get_booking_status`
  - `reschedule_booking`
- **Multi-turn Conversation Memory** using `chat_history` (`MessagesPlaceholder`)
- **SQLite3 Persistence** with parameterized SQL, `BEGIN IMMEDIATE` transactions, indexes, partial unique index preventing double-bookings, and `audit_logs`
- **Patient Validation & Privacy:** Indian mobile number normalization (`+91`), name validation, past-slot rejection, booking ID validation, phone verification before revealing/modifying existing bookings, and automatic log redaction
- **Healthcare-Themed Streamlit UI** with live sidebar doctor availability, privacy-safe bookings list, emergency disclaimer (**112**), and optional **role-gated Admin Dashboard**
- **Optional FastAPI REST API** (`POST /chat`, `GET /health`)
- **Automated Pytest Suite** using isolated temporary SQLite databases

## 3. Architecture

```mermaid
flowchart TD
    U["Patient / User"] --> UI["Streamlit UI (app.py)"]
    U --> API["FastAPI REST API (api.py)"]
    UI --> AG["LangChain AgentExecutor (agent.py)"]
    API --> AG
    AG --> LLM["OpenAI GPT-4o-mini or Google Gemini (temp=0)"]
    AG --> T["StructuredTool Suite (tools.py)"]
    T --> VAL["Validation Layer (validation.py)"]
    T --> DB["SQLite3 Layer (database.py)"]
    DB --> FILE[("hospital.db: doctors, appointments, audit_logs")]
    UI --> ADM["Admin Dashboard (admin_dashboard.py)"]
    ADM --> DB
```

### How the Agentic Workflow Works

1. User sends a natural-language message (e.g., *"I need a cardiologist tomorrow"*).
2. `AgentExecutor` receives the system prompt guardrails, `chat_history`, and `input`.
3. The LLM decides whether to answer directly (e.g., medical advice refusal / emergency guidance with **112**) or invoke one or more tools.
4. Tools validate inputs via `validation.py` and execute transactional SQL queries in `database.py`.
5. Tool results (JSON) are fed back to the LLM to formulate a grounded, polite receptionist response.
6. The agent always summarizes details and asks for **explicit confirmation** before booking, cancelling, or rescheduling.

## 4. Technology Stack

- **Language:** Python 3.10+
- **Agentic AI:** LangChain 1.x + `langchain-classic` (`create_tool_calling_agent`, `AgentExecutor`, `ChatPromptTemplate`, `MessagesPlaceholder`, `StructuredTool`)
- **LLMs:** OpenAI `gpt-4o-mini` (default) or Google Gemini (`gemini-2.0-flash`)
- **Database:** SQLite3 (with PostgreSQL-ready repository abstraction)
- **Frontend:** Streamlit + custom CSS + Pandas charts
- **Backend API:** FastAPI + Uvicorn + Pydantic
- **Testing & Config:** Pytest, `python-dotenv`, Python `logging`

## 5. Folder Structure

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

## 6. Local Setup Instructions

```bash
# 1. Create virtual environment
python -m venv .venv

# 2. Activate (Windows PowerShell)
.venv\Scripts\activate
# (macOS/Linux: source .venv/bin/activate)

# 3. Install dependencies
pip install -r requirements.txt
```

## 7. Environment Variable Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```bash
copy .env.example .env   # Windows
# cp .env.example .env   # macOS/Linux
```

Variables:

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | `openai` or `google` | `openai` |
| `MODEL_NAME` | Model name for selected provider | `gpt-4o-mini` |
| `OPENAI_API_KEY` | OpenAI API key (when `LLM_PROVIDER=openai`) | unset |
| `GOOGLE_API_KEY` | Google AI Studio API key (when `LLM_PROVIDER=google`) | unset |
| `DATABASE_PATH` | SQLite file path | `hospital.db` |
| `LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | `INFO` |
| `ADMIN_USERNAME` | Optional Admin Dashboard username | disabled |
| `ADMIN_PASSWORD` | Optional Admin Dashboard password | disabled |

Never commit `.env` to GitHub.

## 8. Database Initialization

```bash
python database.py
```

This creates `hospital.db` with tables `doctors`, `appointments`, and `audit_logs`, indexes (including a partial unique index blocking double-bookings), and idempotently seeds:

- **Dr. Sharma** – Cardiology
- **Dr. Mehta** – Cardiology
- **Dr. Iyer** – Dermatology
- **Dr. Rao** – General

Each doctor is seeded with 3 realistic future ISO 8601 appointment slots relative to today.

## 9. Run the Streamlit App

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (typically `http://localhost:8501`).

## 10. Run the FastAPI Backend

```bash
uvicorn api:app --reload
```

Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`.

- **GET `/health`** – Returns service, database, and LLM provider status.
- **POST `/chat`** – Accepts `{"message": "...", "session_id": "..."}` and returns `{"response": "...", "session_id": "..."}`.

## 11. Tool-Calling Implementation

Every tool in `tools.py` is constructed with `StructuredTool.from_function` and a strict Pydantic `args_schema`. The LLM receives the JSON schema and chooses when to invoke each tool. All reads and writes go directly to SQLite using parameterized queries inside explicit `BEGIN IMMEDIATE` transactions.

## 12. Conversation Memory

- **Streamlit (`app.py`)** keeps per-user turns in `st.session_state["messages"]` and converts them to LangChain `HumanMessage` / `AIMessage` objects passed into `AgentExecutor` via `chat_history`.
- **FastAPI (`api.py`)** keeps bounded per-session `chat_history` in a thread-safe `SessionHistoryStore`.
- Conversation history is kept strictly separate from persistent appointment records in SQLite, and never substitutes for booking ownership verification (`verification_phone`).

## 13. Testing Instructions

```bash
pytest -v
```

All tests use isolated temporary SQLite databases and mocked LLM responses where applicable, so **no paid API key is required** to run the test suite.

## 14. GitHub Upload Instructions

```bash
git init
git add .
git commit -m "Initial commit: MediBook AI appointment booking chatbot"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

Before pushing, confirm `.env`, `*.db`, and `.streamlit/secrets.toml` are ignored by `.gitignore`.

## 15. Streamlit Community Cloud Deployment

1. Push the repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your GitHub account.
3. Click **New app**, select your repository, branch `main`, and main file path `app.py`.
4. Streamlit Community Cloud automatically installs dependencies from `requirements.txt`.
5. Open **Settings → Secrets** and add:

```toml
LLM_PROVIDER = "openai"
MODEL_NAME = "gpt-4o-mini"
OPENAI_API_KEY = "sk-your-real-openai-key"
DATABASE_PATH = "hospital.db"
# Optional admin dashboard credentials:
# ADMIN_USERNAME = "admin"
# ADMIN_PASSWORD = "use-a-strong-unique-password"
```

6. Click **Save** and restart/redeploy the app. Verify the header badge shows your configured provider and test a doctor search query.

> **Important Persistence Limitation:** Local SQLite files (`hospital.db`) on Streamlit Community Cloud are ephemeral and **not guaranteed to persist** across app restarts, sleeps, or redeployments. For persistent production storage, migrate `database.py` to a managed **PostgreSQL** database (e.g., Neon, Supabase, or AWS RDS) using `psycopg` and SQL connection pooling.

## 16. Screenshots Placeholder

> *Add screenshots of the Patient Assistant chat view, sidebar availability panel, booking confirmation, and Admin Dashboard here after running locally.*

- `docs/screenshot-chat.png` *(placeholder)*
- `docs/screenshot-admin.png` *(placeholder)*

## 17. Known Limitations

- SQLite is single-writer and ephemeral on serverless/cloud-hosted platforms like Streamlit Community Cloud.
- Admin dashboard authentication uses environment-configured single credentials rather than enterprise SSO/OAuth.
- Phone verification protects booking lookup/cancellation/rescheduling in the prototype, but real-world healthcare apps require SMS OTP verification and encryption at rest.
- No HIPAA / DISHA / DPDP Act compliance certification, rate limiting, or WAF is included.

## 18. Future Enhancements

- Migrate persistence layer to managed **PostgreSQL** + Alembic migrations.
- Add **SMS/WhatsApp OTP verification** and automated appointment reminders.
- Integrate JWT/OAuth2 RBAC and per-user audit trails for staff portals.
- Add multilingual support (Hindi, Tamil, Telugu, etc.) and voice input.
- Add Docker / Compose deployment and CI/CD pipelines (GitHub Actions + pytest).
