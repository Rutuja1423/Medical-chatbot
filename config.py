"""Application configuration loader supporting .env and Streamlit Secrets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "google": "gemini-2.0-flash",
}


def _read_setting(key: str, default: str = "") -> str:
    """Read a configuration value from environment variables or Streamlit secrets."""
    value = os.getenv(key)
    if value is not None and value.strip() != "":
        return value.strip()

    # Fallback for Streamlit Community Cloud Secrets without hard-requiring Streamlit.
    try:
        import streamlit as st

        if key in st.secrets:
            secret_value = str(st.secrets[key]).strip()
            if secret_value:
                return secret_value
    except Exception:
        pass

    return default


class Settings(BaseModel):
    """Typed runtime configuration for MediBook AI."""

    llm_provider: Literal["openai", "google"] = Field(default="openai")
    model_name: str = Field(default="gpt-4o-mini")
    openai_api_key: Optional[str] = Field(default=None)
    google_api_key: Optional[str] = Field(default=None)
    database_path: str = Field(default="hospital.db")
    temperature: float = Field(default=0.0)
    log_level: str = Field(default="INFO")
    hospital_name: str = Field(default="MediCare Multispeciality Hospital")
    emergency_number: str = Field(default="112")
    admin_username: Optional[str] = Field(default=None)
    admin_password: Optional[str] = Field(default=None)

    def resolved_database_path(self) -> str:
        """Return an absolute database path (preserving ':memory:')."""
        if self.database_path == ":memory:":
            return self.database_path
        db_path = Path(self.database_path)
        if db_path.is_absolute():
            return str(db_path)
        return str((BASE_DIR / db_path).resolve())

    def active_api_key(self) -> Optional[str]:
        """Return the API key for the currently selected LLM provider."""
        if self.llm_provider == "openai":
            return self.openai_api_key
        return self.google_api_key

    def is_admin_enabled(self) -> bool:
        """Return True only when both admin credentials are explicitly configured."""
        return bool(self.admin_username and self.admin_password)


def load_settings() -> Settings:
    """Load settings fresh from environment variables and optional Streamlit secrets."""
    raw_provider = _read_setting("LLM_PROVIDER", "openai").lower()
    if raw_provider not in ("openai", "google"):
        raw_provider = "openai"

    default_model = DEFAULT_MODELS[raw_provider]
    model_name = _read_setting("MODEL_NAME", default_model)

    openai_key = _read_setting("OPENAI_API_KEY") or None
    google_key = _read_setting("GOOGLE_API_KEY") or None
    # Treat obvious placeholder values from .env.example as unset.
    if openai_key and openai_key.startswith("your_"):
        openai_key = None
    if google_key and google_key.startswith("your_"):
        google_key = None

    admin_user = _read_setting("ADMIN_USERNAME") or None
    admin_pass = _read_setting("ADMIN_PASSWORD") or None

    return Settings(
        llm_provider=raw_provider,  # type: ignore[arg-type]
        model_name=model_name,
        openai_api_key=openai_key,
        google_api_key=google_key,
        database_path=_read_setting("DATABASE_PATH", "hospital.db"),
        temperature=0.0,
        log_level=_read_setting("LOG_LEVEL", "INFO"),
        admin_username=admin_user,
        admin_password=admin_pass,
    )
