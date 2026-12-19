"""Application configuration loader supporting .env and Streamlit Secrets."""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from logger_config import get_logger

logger = get_logger("config")

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

# Current generally available default models as of late 2026.
DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "google": "gemini-3.8-flash",
}

# Known retired/shut-down Gemini identifiers that must not be used silently.
RETIRED_GEMINI_MODELS: frozenset[str] = frozenset(
    {
        "gemini-pro",
        "gemini-1.0-pro",
        "gemini-1.5-pro",
        "gemini-1.5-flash",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash",
    }
)


def _read_setting(key: str, default: str = "") -> str:
    """Read a configuration value from environment variables or Streamlit secrets."""
    value = os.getenv(key)
    if value is not None and value.strip() != "":
        return value.strip()

    try:
        import streamlit as st

        if key in st.secrets:
            secret_value = str(st.secrets[key]).strip()
            if secret_value:
                return secret_value
    except Exception:
        pass

    return default


def hash_passcode_sha256(passcode: str, salt: str = "medibook-staff-v1") -> str:
    """Compute a deterministic salted PBKDF2-HMAC-SHA256 hex digest for a passcode."""
    return hashlib.pbkdf2_hmac(
        "sha256",
        passcode.encode("utf-8"),
        salt.encode("utf-8"),
        iterations=120_000,
    ).hex()


class Settings(BaseModel):
    """Typed runtime configuration for MediBook AI."""

    llm_provider: Literal["openai", "google"] = Field(default="google")
    model_name: str = Field(default="gemini-3.8-flash")
    openai_api_key: Optional[str] = Field(default=None)
    google_api_key: Optional[str] = Field(default=None)
    database_path: str = Field(default="hospital.db")
    temperature: float = Field(default=0.0)
    log_level: str = Field(default="INFO")
    hospital_name: str = Field(default="MediCare Multispeciality Hospital")
    emergency_number: str = Field(default="112")
    staff_passcode: Optional[str] = Field(default=None)
    staff_passcode_hash: Optional[str] = Field(default=None)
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
        """Return True when staff passcode, passcode hash, or admin credentials are configured."""
        return bool(
            self.staff_passcode_hash
            or self.staff_passcode
            or (self.admin_username and self.admin_password)
            or self.admin_password
        )

    def verify_staff_passcode(self, candidate: str) -> bool:
        """Verify a staff passcode securely using constant-time PBKDF2/HMAC checks."""
        if not candidate or not self.is_admin_enabled():
            return False

        # Prefer pre-hashed PBKDF2-SHA256 digest when provided.
        if self.staff_passcode_hash:
            digest = hash_passcode_sha256(candidate)
            if hmac.compare_digest(digest, self.staff_passcode_hash.lower()):
                return True
            # Also support plain SHA-256 hex digest if an operator supplied one.
            raw_sha = hashlib.sha256(candidate.encode("utf-8")).hexdigest()
            if hmac.compare_digest(raw_sha, self.staff_passcode_hash.lower()):
                return True
            return False

        # Compare against env-configured plaintext passcode using PBKDF2 + compare_digest.
        expected = self.staff_passcode or self.admin_password
        if not expected:
            return False
        expected_hash = hash_passcode_sha256(expected)
        candidate_hash = hash_passcode_sha256(candidate)
        return hmac.compare_digest(candidate_hash, expected_hash)


def _is_unset_placeholder(val: Optional[str]) -> bool:
    if not val:
        return True
    lowered = val.lower()
    return lowered.startswith("your_") or lowered in {"changeme", "replace_me"}


def load_settings() -> Settings:
    """Load settings fresh from environment variables and optional Streamlit secrets."""
    openai_key = _read_setting("OPENAI_API_KEY") or None
    google_key = _read_setting("GOOGLE_API_KEY") or _read_setting("GEMINI_API_KEY") or None

    if _is_unset_placeholder(openai_key):
        openai_key = None
    if _is_unset_placeholder(google_key):
        google_key = None

    raw_provider = _read_setting("LLM_PROVIDER", "").lower()
    if raw_provider not in ("openai", "google"):
        # Auto-select whichever provider has an API key configured; default to google.
        if openai_key and not google_key:
            raw_provider = "openai"
        else:
            raw_provider = "google"

    default_model = DEFAULT_MODELS[raw_provider]
    model_name = _read_setting("MODEL_NAME", default_model)

    # Guard against common provider/model mismatch in .env or Secrets.
    lower_model = model_name.lower()
    if raw_provider == "google" and (
        lower_model.startswith("gpt-")
        or lower_model.startswith("o1")
        or lower_model.startswith("o3")
    ):
        logger.warning(
            "Model '%s' does not match provider 'google'; using '%s'.",
            model_name,
            default_model,
        )
        model_name = default_model
    elif raw_provider == "google" and lower_model in RETIRED_GEMINI_MODELS:
        logger.warning(
            "Gemini model '%s' is retired/deprecated; using current GA model '%s'.",
            model_name,
            default_model,
        )
        model_name = default_model
    elif raw_provider == "openai" and lower_model.startswith("gemini-"):
        logger.warning(
            "Model '%s' does not match provider 'openai'; using '%s'.",
            model_name,
            default_model,
        )
        model_name = default_model

    staff_passcode = _read_setting("STAFF_PASSCODE") or None
    staff_passcode_hash = _read_setting("STAFF_PASSCODE_HASH") or None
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
        staff_passcode=staff_passcode,
        staff_passcode_hash=staff_passcode_hash,
        admin_username=admin_user,
        admin_password=admin_pass,
    )
