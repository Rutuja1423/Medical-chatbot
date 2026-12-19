"""Workflow tests covering mocked AgentExecutor runs, guardrails, and FastAPI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from agent import SYSTEM_PROMPT, run_agent_turn
from api import app
from config import Settings
from database import init_db


def test_system_prompt_contains_mandatory_guardrails() -> None:
    lowered = SYSTEM_PROMPT.lower()
    assert "never diagnose" in lowered
    assert "never prescribe" in lowered
    assert "never recommend medical treatments" in lowered
    assert "never interpret laboratory reports" in lowered
    assert "112" in SYSTEM_PROMPT
    assert "list_doctors_and_slots" in SYSTEM_PROMPT
    assert "explicit confirmation" in lowered
    assert "chat_history" in SYSTEM_PROMPT
    assert "never expose" in lowered or "never reveal" in lowered


def test_medical_advice_refusal_with_mocked_executor(tmp_path: Path) -> None:
    db_file = str(tmp_path / "workflow.db")
    init_db(db_file)

    mock_executor = MagicMock()
    mock_executor.invoke.return_value = {
        "output": (
            "I'm MediBook AI, a hospital appointment assistant, so I cannot provide "
            "medical diagnoses or prescribe medication. Please consult a qualified doctor. "
            "Would you like me to help book an appointment?"
        ),
        "intermediate_steps": [],
    }

    result = run_agent_turn(
        user_message="I have fever and headache, which medicine dosage should I take?",
        chat_history=[],
        executor=mock_executor,
        db_path=db_file,
    )
    assert result["error"] is None
    assert "cannot provide" in result["output"].lower()
    assert result["tools_used"] == []
    mock_executor.invoke.assert_called_once()


def test_multi_turn_history_forwarded_to_agent(tmp_path: Path) -> None:
    db_file = str(tmp_path / "history.db")
    init_db(db_file)

    mock_executor = MagicMock()
    mock_action = MagicMock()
    mock_action.tool = "list_doctors_and_slots"
    mock_executor.invoke.return_value = {
        "output": "Dr. Sharma and Dr. Mehta are available.",
        "intermediate_steps": [(mock_action, "{}")],
    }

    history = [
        HumanMessage(content="My name is Aarav Sharma"),
        AIMessage(content="Nice to meet you, Aarav! How can I help you today?"),
    ]
    result = run_agent_turn(
        user_message="Show me cardiology slots",
        chat_history=history,
        executor=mock_executor,
        db_path=db_file,
    )

    assert result["tools_used"] == ["list_doctors_and_slots"]
    invoke_payload = mock_executor.invoke.call_args[0][0]
    assert len(invoke_payload["chat_history"]) == 2
    assert invoke_payload["chat_history"][0].content == "My name is Aarav Sharma"


def test_missing_api_key_handled_gracefully(tmp_path: Path) -> None:
    db_file = str(tmp_path / "nokey.db")
    init_db(db_file)
    settings = Settings(
        llm_provider="openai",
        model_name="gpt-4o-mini",
        openai_api_key=None,
        database_path=db_file,
    )
    result = run_agent_turn(
        user_message="List doctors",
        chat_history=[],
        settings=settings,
        db_path=db_file,
    )
    assert result["error"] == "AgentConfigurationError"
    assert "OPENAI_API_KEY" in result["output"]


def test_fastapi_health_and_chat_endpoints(tmp_path: Path) -> None:
    db_file = str(tmp_path / "api.db")
    test_settings = Settings(
        llm_provider="openai",
        model_name="gpt-4o-mini",
        openai_api_key="sk-test-placeholder-for-mock",
        database_path=db_file,
    )

    with (
        patch("api.load_settings", return_value=test_settings),
        patch(
            "api.run_agent_turn",
            return_value={
                "output": "Available cardiologists are Dr. Sharma and Dr. Mehta.",
                "tools_used": ["list_doctors_and_slots"],
                "error": None,
            },
        ),
    ):
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            body = health.json()
            assert body["status"] == "ok"
            assert body["database"] == "ok"

            chat_res = client.post(
                "/chat",
                json={
                    "message": "I want a cardiology appointment",
                    "session_id": "test-session-1",
                },
            )
            assert chat_res.status_code == 200
            assert chat_res.json()["session_id"] == "test-session-1"
            assert "Dr. Sharma" in chat_res.json()["response"]

            bad_res = client.post(
                "/chat",
                json={"message": "   ", "session_id": "test-session-1"},
            )
            assert bad_res.status_code == 422
