"""Unit tests for patient, phone, date/time, booking ID validation, and log redaction."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from logger_config import redact_sensitive_text
from validation import (
    ValidationError,
    format_slot_display,
    generate_booking_id,
    mask_patient_name,
    mask_phone,
    normalize_slot_iso,
    validate_and_normalize_phone,
    validate_booking_id,
    validate_future_slot,
    validate_patient_name,
)


def test_validate_patient_name_valid() -> None:
    assert validate_patient_name("  Aarav   Sharma  ") == "Aarav Sharma"
    assert validate_patient_name("Dr. R. K. Verma") == "Dr. R. K. Verma"
    assert validate_patient_name("O'Brien-Nair") == "O'Brien-Nair"


@pytest.mark.parametrize("bad_name", ["", "   ", "A", "A" * 101, "12345", "John@Doe"])
def test_validate_patient_name_invalid(bad_name: str) -> None:
    with pytest.raises(ValidationError):
        validate_patient_name(bad_name)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("9876543210", "+919876543210"),
        ("+919876543210", "+919876543210"),
        ("+91 98765 43210", "+919876543210"),
        ("+91-98765-43210", "+919876543210"),
        ("919876543210", "+919876543210"),
        ("09876543210", "+919876543210"),
        ("6000000001", "+916000000001"),
    ],
)
def test_validate_and_normalize_phone_valid(raw: str, expected: str) -> None:
    assert validate_and_normalize_phone(raw) == expected


@pytest.mark.parametrize(
    "bad_phone",
    [
        "",
        "1234567890",  # Invalid Indian prefix (must start with 6-9).
        "5876543210",
        "987654321",  # 9 digits.
        "98765432101",  # 11 digits without valid prefix.
        "+14155552671",  # Non-Indian country code.
        "98765abc10",
        "not-a-phone",
    ],
)
def test_validate_and_normalize_phone_invalid(bad_phone: str) -> None:
    with pytest.raises(ValidationError):
        validate_and_normalize_phone(bad_phone)


def test_mask_phone_and_name() -> None:
    assert mask_phone("+919876543210") == "+91 ******3210"
    assert mask_patient_name("Aarav Sharma") == "A*** S***"


def test_slot_normalization_and_past_rejection() -> None:
    future = (datetime.now() + timedelta(days=2)).replace(hour=10, minute=30, second=0, microsecond=0)
    iso = future.isoformat(timespec="seconds")
    assert normalize_slot_iso(iso) == iso
    assert validate_future_slot(iso) == iso
    assert "at" in format_slot_display(iso)

    past = (datetime.now() - timedelta(days=1)).replace(hour=10, minute=0, second=0, microsecond=0)
    with pytest.raises(ValidationError, match="past"):
        validate_future_slot(past.isoformat(timespec="seconds"))


def test_booking_id_generation_and_validation() -> None:
    bid = generate_booking_id()
    assert bid.startswith("MED-")
    assert validate_booking_id(bid.lower()) == bid

    for invalid in ["", "INVALID", "MED-12", "BOOK-12345678"]:
        with pytest.raises(ValidationError):
            validate_booking_id(invalid)


def test_log_redaction_strips_keys_and_phones() -> None:
    sample = "Key sk-proj1234567890abcdef and Google AIzaSyA123456789012345678901 and +919876543210"
    redacted = redact_sensitive_text(sample)
    assert "sk-proj1234567890abcdef" not in redacted
    assert "AIzaSyA123456789012345678901" not in redacted
    assert "9876543210" not in redacted
    assert "[REDACTED_API_KEY]" in redacted
    assert "[REDACTED_PHONE]" in redacted
