"""Optional FastAPI REST backend for MediBook AI."""

from __future__ import annotations

import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, status
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field

from agent import run_agent_turn
from config import load_settings
from database import DatabaseError, get_connection, init_db
from logger_config import get_logger, setup_logging

MAX_SESSIONS = 500
MAX_MESSAGES_PER_SESSION = 40

logger = get_logger("api")


class SessionHistoryStore:
    """Thread-safe bounded in-memory chat history store keyed by session_id.

    NOTE: This stores conversation context ONLY — never appointment records,
    which are always persisted directly in SQLite.
    """

    def __init__(
        self,
        max_sessions: int = MAX_SESSIONS,
        max_messages: int = MAX_MESSAGES_PER_SESSION,
    ) -> None:
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, list[BaseMessage]] = OrderedDict()
        self._max_sessions = max_sessions
        self._max_messages = max_messages

    def get(self, session_id: str) -> list[BaseMessage]:
        with self._lock:
            history = self._sessions.get(session_id)
            if history is None:
                return []
            self._sessions.move_to_end(session_id)
            return list(history)

    def append_turn(self, session_id: str, user_msg: str, ai_msg: str) -> None:
        with self._lock:
            history = self._sessions.setdefault(session_id, [])
            history.append(HumanMessage(content=user_msg))
            history.append(AIMessage(content=ai_msg))
            if len(history) > self._max_messages:
                self._sessions[session_id] = history[-self._max_messages :]
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)


session_store = SessionHistoryStore()


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Patient message in natural language.",
    )
    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Unique conversation session identifier.",
    )


class ChatResponse(BaseModel):
    response: str = Field(..., description="MediBook AI assistant response.")
    session_id: str = Field(..., description="Echoed session identifier.")


class HealthResponse(BaseModel):
    status: str
    service: str
    database: str
    llm_provider: str


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = load_settings()
    setup_logging(settings.log_level)
    try:
        init_db(settings.resolved_database_path())
    except DatabaseError:
        logger.error("Database initialization failed during FastAPI startup.")
    yield


app = FastAPI(
    title="MediBook AI API",
    description="REST API for the MediBook AI Agentic Medical Appointment Booking Chatbot.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Return application and database health status without exposing secrets."""
    settings = load_settings()
    db_status = "ok"
    try:
        with get_connection(settings.resolved_database_path()) as conn:
            conn.execute("SELECT 1").fetchone()
    except DatabaseError:
        db_status = "unavailable"

    overall_status = "ok" if db_status == "ok" else "degraded"
    return HealthResponse(
        status=overall_status,
        service="MediBook AI",
        database=db_status,
        llm_provider=settings.llm_provider,
    )


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(request: ChatRequest) -> ChatResponse:
    """Process one conversational turn using the LangChain tool-calling agent."""
    cleaned_message = request.message.strip()
    cleaned_session = request.session_id.strip()

    if not cleaned_message:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Message cannot be blank.",
        )
    if not cleaned_session:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="session_id cannot be blank.",
        )

    settings = load_settings()
    try:
        init_db(settings.resolved_database_path())
    except DatabaseError:
        logger.error("Database unavailable when handling /chat request.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The appointment database is temporarily unavailable.",
        )

    history = session_store.get(cleaned_session)
    result = run_agent_turn(
        user_message=cleaned_message,
        chat_history=history,
        settings=settings,
        db_path=settings.resolved_database_path(),
    )

    if result["error"] == "AgentConfigurationError":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI service is not configured. Please check server API key settings.",
        )

    reply = result["output"]
    session_store.append_turn(cleaned_session, cleaned_message, reply)
    return ChatResponse(response=reply, session_id=cleaned_session)
