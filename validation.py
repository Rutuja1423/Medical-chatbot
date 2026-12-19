"""Patient, phone number, slot date/time, and booking ID validation helpers."""

from __future__ import annotations

import re
import secrets
from datetime import datetime
from typing import Optional

NAME_MAX_LENGTH = 100
NAME_MIN_LENGTH = 2

# Accepts letters (ASCII & accented/Indic), spaces, dots, hyphens, and apostrophes.
_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z\s.\-']*$")

# Matches normalized 10-digit Indian mobile numbers starting with 6, 7, 8, or 9.
_INDIAN_MOBILE_10_DIGIT = re.compile(r"^[6-9]\d{9}$")

# Matches generated booking IDs such as MED-A1B2C3D4.
_BOOKING_ID_PATTERN = re.compile(r"^MED-[A-Z0-9]{6,12}$")

_ACCEPTED_DATETIME_FORMATS: tuple[str, ...] = (
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%d-%m-%Y %H:%M",
    "%d/%m/%Y %H:%M",
    "%Y-%m-%d %I:%M %p",
    "%d %b %Y %I:%M %p",
    "%d %B %Y %I:%M %p",
)


class ValidationError(ValueError):
    """Raised when user-supplied appointment input fails validation."""


def validate_patient_name(name: str) -> str:
    """Validate and normalize a patient's full name."""
    if not isinstance(name, str):
        raise ValidationError("Patient name must be text.")

    cleaned = " ".join(name.strip().split())
    if not cleaned:
        raise ValidationError("Patient name cannot be empty.")
    if len(cleaned) < NAME_MIN_LENGTH:
        raise ValidationError(
            f"Patient name must be at least {NAME_MIN_LENGTH} characters long."
        )
    if len(cleaned) > NAME_MAX_LENGTH:
        raise ValidationError(
            f"Patient name must not exceed {NAME_MAX_LENGTH} characters."
        )
    if not _NAME_PATTERN.match(cleaned):
        raise ValidationError(
            "Patient name may contain only letters, spaces, dots, hyphens, or apostrophes."
        )
    return cleaned


def validate_and_normalize_phone(phone: str) -> str:
    """Validate an Indian mobile number and normalize it to +91XXXXXXXXXX."""
    if not isinstance(phone, str):
        raise ValidationError("Phone number must be text.")

    raw = phone.strip()
    if not raw:
        raise ValidationError("Phone number cannot be empty.")

    # Remove common formatting characters while preserving a leading '+'.
    cleaned = re.sub(r"[\s\-()]", "", raw)

    # Reject letters or unexpected symbols.
    if not re.fullmatch(r"\+?\d+", cleaned):
        raise ValidationError(
            "Phone number contains invalid characters. Use a 10-digit Indian mobile number (optionally prefixed with +91)."
        )

    if cleaned.startswith("+91"):
        digits = cleaned[3:]
    elif cleaned.startswith("+"):
        raise ValidationError(
            "Only Indian mobile numbers (+91) are accepted."
        )
    elif len(cleaned) == 12 and cleaned.startswith("91"):
        digits = cleaned[2:]
    elif len(cleaned) == 11 and cleaned.startswith("0"):
        digits = cleaned[1:]
    else:
        digits = cleaned

    if not _INDIAN_MOBILE_10_DIGIT.match(digits):
        raise ValidationError(
            "Please enter a valid 10-digit Indian mobile number starting with 6, 7, 8, or 9 (optional +91 prefix)."
        )

    return f"+91{digits}"


def mask_phone(phone: str) -> str:
    """Return a privacy-safe masked phone representation showing only last 4 digits."""
    digits = re.sub(r"\D", "", str(phone))
    if len(digits) < 4:
        return "******"
    return f"+91 ******{digits[-4:]}"


def parse_slot_datetime(slot_time: str) -> datetime:
    """Parse an ISO 8601 or common human-entered appointment date/time string."""
    if not isinstance(slot_time, str) or not slot_time.strip():
        raise ValidationError("Appointment date and time cannot be empty.")

    raw = slot_time.strip()
    # Strip trailing timezone Z or offset cleanly if present; store naive local ISO 8601.
    iso_candidate = raw.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(iso_candidate)
        return parsed.replace(tzinfo=None)
    except ValueError:
        pass

    for fmt in _ACCEPTED_DATETIME_FORMATS:
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue

    raise ValidationError(
        "Invalid appointment date/time format. Please use ISO 8601 format (e.g., 2026-12-20T10:00:00)."
    )


def normalize_slot_iso(slot_time: str) -> str:
    """Normalize an appointment slot timestamp to canonical ISO 8601 (YYYY-MM-DDTHH:MM:00)."""
    dt = parse_slot_datetime(slot_time)
    return dt.replace(second=0, microsecond=0).isoformat(timespec="seconds")


def validate_future_slot(slot_time: str, now: Optional[datetime] = None) -> str:
    """Ensure the requested appointment slot is strictly in the future."""
    normalized = normalize_slot_iso(slot_time)
    slot_dt = datetime.fromisoformat(normalized)
    reference = (now or datetime.now()).replace(tzinfo=None)

    if slot_dt <= reference:
        raise ValidationError(
            f"Appointment time ({format_slot_display(normalized)}) is in the past. Please choose a future slot."
        )
    return normalized


def format_slot_display(slot_time: str) -> str:
    """Format an ISO 8601 slot timestamp into a friendly readable string."""
    try:
        dt = parse_slot_datetime(slot_time)
        hour_str = dt.strftime("%I:%M %p").lstrip("0")
        return f"{dt.strftime('%a, %d %b %Y')} at {hour_str}"
    except ValidationError:
        return str(slot_time)


def generate_booking_id() -> str:
    """Generate a collision-resistant booking identifier (e.g., MED-A1B2C3D4)."""
    return f"MED-{secrets.token_hex(4).upper()}"


def validate_booking_id(booking_id: str) -> str:
    """Normalize and validate the structure of a booking ID."""
    if not isinstance(booking_id, str):
        raise ValidationError("Booking ID must be text.")

    cleaned = booking_id.strip().upper()
    if not cleaned:
        raise ValidationError("Booking ID cannot be empty.")
    if not _BOOKING_ID_PATTERN.match(cleaned):
        raise ValidationError(
            "Invalid booking ID format. Expected a booking ID like MED-A1B2C3D4."
        )
    return cleaned


def mask_patient_name(name: str) -> str:
    """Mask a patient's name for aggregate dashboard views (e.g., 'Aarav Sharma' -> 'A*** S***')."""
    parts = str(name).strip().split()
    if not parts:
        return "Patient"
    return " ".join(f"{part[0]}***" for part in parts if part)
