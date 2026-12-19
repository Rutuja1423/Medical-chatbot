"""SQLite persistence layer for MediBook AI.

Designed with parameterized queries, explicit BEGIN IMMEDIATE transactions,
and a repository-style interface that can later be migrated to PostgreSQL.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator, Optional

from config import load_settings
from logger_config import get_logger
from validation import (
    ValidationError,
    format_slot_display,
    generate_booking_id,
    mask_patient_name,
    mask_phone,
    normalize_slot_iso,
    parse_slot_datetime,
    validate_and_normalize_phone,
    validate_booking_id,
    validate_future_slot,
    validate_patient_name,
)

logger = get_logger("database")


class DatabaseError(RuntimeError):
    """Base error for database operations."""


class DoctorNotFoundError(DatabaseError):
    """Raised when the requested doctor does not exist."""


class SlotUnavailableError(DatabaseError):
    """Raised when a requested appointment slot is unavailable or already booked."""


class DuplicateBookingError(DatabaseError):
    """Raised when a patient tries to book a duplicate active appointment."""


class BookingNotFoundError(DatabaseError):
    """Raised when a booking ID cannot be found."""


class BookingAlreadyCancelledError(DatabaseError):
    """Raised when attempting to cancel or modify an already cancelled booking."""


class AuthorizationError(DatabaseError):
    """Raised when caller verification details do not match the booking owner."""


def _default_db_path() -> str:
    return load_settings().resolved_database_path()


def _utc_now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat(timespec="seconds")


def _build_seed_slots(day_offsets_hours: list[tuple[int, int, int]]) -> list[str]:
    """Generate sorted ISO 8601 future appointment slots relative to today."""
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    slots: list[str] = []
    for days_ahead, hour, minute in day_offsets_hours:
        slot = today + timedelta(days=days_ahead, hours=hour, minutes=minute)
        slots.append(slot.isoformat(timespec="seconds"))
    return sorted(slots)


def _get_seed_doctors() -> list[tuple[str, str, list[str]]]:
    """Return initial dummy hospital doctors with realistic future slots."""
    return [
        (
            "Dr. Sharma",
            "Cardiology",
            _build_seed_slots([(1, 10, 0), (2, 11, 30), (3, 15, 0)]),
        ),
        (
            "Dr. Mehta",
            "Cardiology",
            _build_seed_slots([(1, 14, 0), (2, 16, 0), (4, 10, 30)]),
        ),
        (
            "Dr. Iyer",
            "Dermatology",
            _build_seed_slots([(1, 11, 0), (2, 15, 30), (3, 10, 0)]),
        ),
        (
            "Dr. Rao",
            "General",
            _build_seed_slots([(1, 9, 30), (1, 16, 30), (2, 10, 0)]),
        ),
    ]


@contextmanager
def get_connection(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection with row dictionary access."""
    resolved = db_path if db_path is not None else _default_db_path()
    if resolved != ":memory:":
        Path(resolved).parent.mkdir(parents=True, exist_ok=True)

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(
            resolved,
            timeout=10.0,
            isolation_level=None,  # Explicit transaction control (BEGIN IMMEDIATE).
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        if resolved != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
        yield conn
    except sqlite3.Error as exc:
        logger.error("SQLite connection error: %s", exc)
        raise DatabaseError("Unable to access the hospital database.") from exc
    finally:
        if conn is not None:
            conn.close()


def _record_audit_log(
    conn: sqlite3.Connection,
    booking_id: Optional[str],
    action: str,
    details: str,
) -> None:
    """Insert an audit trail entry within the caller's active transaction."""
    conn.execute(
        """
        INSERT INTO audit_logs (booking_id, action, timestamp, details)
        VALUES (?, ?, ?, ?)
        """,
        (booking_id, action, _utc_now_iso(), details),
    )


def init_db(db_path: Optional[str] = None) -> str:
    """Create database tables, indexes, and idempotently seed default doctors."""
    resolved = db_path if db_path is not None else _default_db_path()

    with get_connection(resolved) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS doctors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    specialty TEXT NOT NULL,
                    available_slots TEXT NOT NULL
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS appointments (
                    booking_id TEXT PRIMARY KEY,
                    patient_name TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    doctor_name TEXT NOT NULL,
                    slot_time TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Confirmed'
                        CHECK (status IN ('Confirmed', 'Cancelled')),
                    created_at TEXT NOT NULL
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    booking_id TEXT,
                    action TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    details TEXT
                )
                """
            )

            # Indexes for fast lookups and engine-level double-booking protection.
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_doctors_specialty ON doctors (specialty)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_appointments_doctor_slot ON appointments (doctor_name, slot_time)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_appointments_phone_slot ON appointments (phone, slot_time)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_appointments_status ON appointments (status)"
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_active_doctor_slot
                ON appointments (doctor_name, slot_time)
                WHERE status = 'Confirmed'
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_logs_booking_id ON audit_logs (booking_id)"
            )

            # Idempotent doctor seeding.
            for name, specialty, slots in _get_seed_doctors():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO doctors (name, specialty, available_slots)
                    VALUES (?, ?, ?)
                    """,
                    (name, specialty, json.dumps(slots)),
                )

            conn.execute("COMMIT")
            logger.info("Database initialized successfully at %s", resolved)
            return resolved
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            logger.error("Failed to initialize database: %s", exc)
            raise DatabaseError("Database initialization failed.") from exc


def _parse_slots_json(raw_slots: str) -> list[str]:
    """Safely deserialize a doctor's available_slots JSON text column."""
    try:
        data = json.loads(raw_slots)
        if isinstance(data, list):
            return [str(item) for item in data]
    except (json.JSONDecodeError, TypeError):
        logger.warning("Malformed available_slots JSON encountered in doctors table.")
    return []


def _find_doctor_row(
    conn: sqlite3.Connection, doctor_name: str
) -> Optional[sqlite3.Row]:
    """Look up a doctor row case-insensitively by full or trimmed name."""
    cleaned = doctor_name.strip()
    row = conn.execute(
        "SELECT id, name, specialty, available_slots FROM doctors WHERE LOWER(name) = LOWER(?)",
        (cleaned,),
    ).fetchone()
    if row is not None:
        return row

    # Support convenience queries like "Sharma" matching "Dr. Sharma".
    if not cleaned.lower().startswith("dr"):
        row = conn.execute(
            "SELECT id, name, specialty, available_slots FROM doctors WHERE LOWER(name) = LOWER(?)",
            (f"Dr. {cleaned}",),
        ).fetchone()
    return row


def list_doctors(
    specialty: str = "",
    db_path: Optional[str] = None,
    include_past: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve doctors and their available appointment slots from SQLite."""
    query_specialty = (specialty or "").strip()
    is_general_search = query_specialty.lower() in {"", "all", "any", "everything"}
    now = datetime.now().replace(tzinfo=None)

    with get_connection(db_path) as conn:
        if is_general_search:
            rows = conn.execute(
                "SELECT id, name, specialty, available_slots FROM doctors ORDER BY specialty, name"
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, name, specialty, available_slots
                FROM doctors
                WHERE LOWER(specialty) LIKE LOWER(?) OR LOWER(name) LIKE LOWER(?)
                ORDER BY specialty, name
                """,
                (f"%{query_specialty}%", f"%{query_specialty}%"),
            ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        raw_slots = _parse_slots_json(row["available_slots"])
        filtered_slots: list[str] = []
        for slot in sorted(raw_slots):
            try:
                slot_dt = parse_slot_datetime(slot)
                if include_past or slot_dt > now:
                    filtered_slots.append(normalize_slot_iso(slot))
            except ValidationError:
                continue

        results.append(
            {
                "id": row["id"],
                "name": row["name"],
                "specialty": row["specialty"],
                "available_slots": filtered_slots,
                "formatted_slots": [
                    {
                        "iso": s,
                        "display": format_slot_display(s),
                    }
                    for s in filtered_slots
                ],
            }
        )
    return results


def get_specialties(db_path: Optional[str] = None) -> list[str]:
    """Return a sorted list of distinct hospital specialties."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT DISTINCT specialty FROM doctors ORDER BY specialty"
        ).fetchall()
    return [row["specialty"] for row in rows]


def book_appointment(
    patient_name: str,
    phone: str,
    doctor_name: str,
    slot_time: str,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Atomically validate and book an appointment using BEGIN IMMEDIATE."""
    clean_name = validate_patient_name(patient_name)
    normalized_phone = validate_and_normalize_phone(phone)
    normalized_slot = validate_future_slot(slot_time)

    if not isinstance(doctor_name, str) or not doctor_name.strip():
        raise ValidationError("Doctor name cannot be empty.")

    with get_connection(db_path) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")

            doctor_row = _find_doctor_row(conn, doctor_name)
            if doctor_row is None:
                raise DoctorNotFoundError(
                    f"Doctor '{doctor_name.strip()}' was not found in our hospital directory."
                )

            canonical_doctor = doctor_row["name"]
            slots = _parse_slots_json(doctor_row["available_slots"])
            normalized_available = [normalize_slot_iso(s) for s in slots]

            # Prevent duplicate active appointment for the same patient at this slot.
            dup_row = conn.execute(
                """
                SELECT booking_id FROM appointments
                WHERE phone = ? AND slot_time = ? AND status = 'Confirmed'
                """,
                (normalized_phone, normalized_slot),
            ).fetchone()
            if dup_row is not None:
                raise DuplicateBookingError(
                    f"You already have a confirmed appointment ({dup_row['booking_id']}) at {format_slot_display(normalized_slot)}."
                )

            # Double-booking guard against active appointments for the same doctor & slot.
            taken_row = conn.execute(
                """
                SELECT booking_id FROM appointments
                WHERE doctor_name = ? AND slot_time = ? AND status = 'Confirmed'
                """,
                (canonical_doctor, normalized_slot),
            ).fetchone()
            if taken_row is not None or normalized_slot not in normalized_available:
                raise SlotUnavailableError(
                    f"The slot {format_slot_display(normalized_slot)} with {canonical_doctor} is no longer available."
                )

            # Remove the booked slot (only the first matching occurrence).
            normalized_available.remove(normalized_slot)
            updated_slots_json = json.dumps(sorted(normalized_available))

            conn.execute(
                "UPDATE doctors SET available_slots = ? WHERE id = ?",
                (updated_slots_json, doctor_row["id"]),
            )

            # Generate a unique booking ID.
            booking_id = generate_booking_id()
            while (
                conn.execute(
                    "SELECT 1 FROM appointments WHERE booking_id = ?",
                    (booking_id,),
                ).fetchone()
                is not None
            ):
                booking_id = generate_booking_id()

            created_at = _utc_now_iso()
            conn.execute(
                """
                INSERT INTO appointments (
                    booking_id, patient_name, phone, doctor_name, slot_time, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, 'Confirmed', ?)
                """,
                (
                    booking_id,
                    clean_name,
                    normalized_phone,
                    canonical_doctor,
                    normalized_slot,
                    created_at,
                ),
            )

            _record_audit_log(
                conn,
                booking_id=booking_id,
                action="BOOKED",
                details=(
                    f"Booked with {canonical_doctor} for {normalized_slot} "
                    f"(phone: {mask_phone(normalized_phone)})"
                ),
            )

            conn.execute("COMMIT")
            logger.info(
                "Appointment booked: %s | %s | %s",
                booking_id,
                canonical_doctor,
                normalized_slot,
            )
            return {
                "booking_id": booking_id,
                "patient_name": clean_name,
                "phone_masked": mask_phone(normalized_phone),
                "doctor_name": canonical_doctor,
                "specialty": doctor_row["specialty"],
                "slot_time": normalized_slot,
                "slot_display": format_slot_display(normalized_slot),
                "status": "Confirmed",
                "created_at": created_at,
            }
        except (
            ValidationError,
            DoctorNotFoundError,
            DuplicateBookingError,
            SlotUnavailableError,
        ):
            conn.execute("ROLLBACK")
            raise
        except sqlite3.IntegrityError as exc:
            conn.execute("ROLLBACK")
            logger.warning("Integrity error during booking (likely concurrent slot race): %s", exc)
            raise SlotUnavailableError(
                "This slot was just booked by another patient. Please pick another available slot."
            ) from exc
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            logger.error("SQLite error during booking: %s", exc)
            raise DatabaseError("A database error occurred while booking your appointment.") from exc


def cancel_appointment(
    booking_id: str,
    db_path: Optional[str] = None,
    verification_phone: Optional[str] = None,
) -> dict[str, Any]:
    """Atomically cancel an appointment and restore its slot to the doctor."""
    clean_booking_id = validate_booking_id(booking_id)
    normalized_verify_phone: Optional[str] = None
    if verification_phone is not None and verification_phone.strip() != "":
        normalized_verify_phone = validate_and_normalize_phone(verification_phone)

    with get_connection(db_path) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")

            appt = conn.execute(
                """
                SELECT booking_id, patient_name, phone, doctor_name, slot_time, status, created_at
                FROM appointments
                WHERE booking_id = ?
                """,
                (clean_booking_id,),
            ).fetchone()
            if appt is None:
                raise BookingNotFoundError(
                    f"No appointment found with booking ID '{clean_booking_id}'."
                )

            if (
                normalized_verify_phone is not None
                and appt["phone"] != normalized_verify_phone
            ):
                raise AuthorizationError(
                    "The phone number provided does not match this booking ID."
                )

            if appt["status"] == "Cancelled":
                raise BookingAlreadyCancelledError(
                    f"Appointment '{clean_booking_id}' is already cancelled."
                )

            conn.execute(
                "UPDATE appointments SET status = 'Cancelled' WHERE booking_id = ?",
                (clean_booking_id,),
            )

            # Restore the released slot to the doctor's availability.
            doctor_row = _find_doctor_row(conn, appt["doctor_name"])
            if doctor_row is not None:
                slots = [
                    normalize_slot_iso(s)
                    for s in _parse_slots_json(doctor_row["available_slots"])
                ]
                restored_slot = normalize_slot_iso(appt["slot_time"])
                if restored_slot not in slots:
                    slots.append(restored_slot)
                conn.execute(
                    "UPDATE doctors SET available_slots = ? WHERE id = ?",
                    (json.dumps(sorted(slots)), doctor_row["id"]),
                )

            _record_audit_log(
                conn,
                booking_id=clean_booking_id,
                action="CANCELLED",
                details=(
                    f"Cancelled {appt['doctor_name']} slot {appt['slot_time']} "
                    f"(phone: {mask_phone(appt['phone'])})"
                ),
            )

            conn.execute("COMMIT")
            logger.info(
                "Appointment cancelled: %s | %s | %s",
                clean_booking_id,
                appt["doctor_name"],
                appt["slot_time"],
            )
            return {
                "booking_id": clean_booking_id,
                "patient_name": appt["patient_name"],
                "phone_masked": mask_phone(appt["phone"]),
                "doctor_name": appt["doctor_name"],
                "slot_time": appt["slot_time"],
                "slot_display": format_slot_display(appt["slot_time"]),
                "status": "Cancelled",
            }
        except (
            ValidationError,
            BookingNotFoundError,
            AuthorizationError,
            BookingAlreadyCancelledError,
        ):
            conn.execute("ROLLBACK")
            raise
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            logger.error("SQLite error during cancellation: %s", exc)
            raise DatabaseError(
                "A database error occurred while cancelling your appointment."
            ) from exc


def reschedule_appointment(
    booking_id: str,
    new_slot_time: str,
    db_path: Optional[str] = None,
    verification_phone: Optional[str] = None,
) -> dict[str, Any]:
    """Atomically release the old slot and reserve a new slot for an existing booking."""
    clean_booking_id = validate_booking_id(booking_id)
    normalized_new_slot = validate_future_slot(new_slot_time)
    normalized_verify_phone: Optional[str] = None
    if verification_phone is not None and verification_phone.strip() != "":
        normalized_verify_phone = validate_and_normalize_phone(verification_phone)

    with get_connection(db_path) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")

            appt = conn.execute(
                """
                SELECT booking_id, patient_name, phone, doctor_name, slot_time, status, created_at
                FROM appointments
                WHERE booking_id = ?
                """,
                (clean_booking_id,),
            ).fetchone()
            if appt is None:
                raise BookingNotFoundError(
                    f"No appointment found with booking ID '{clean_booking_id}'."
                )

            if (
                normalized_verify_phone is not None
                and appt["phone"] != normalized_verify_phone
            ):
                raise AuthorizationError(
                    "The phone number provided does not match this booking ID."
                )

            if appt["status"] == "Cancelled":
                raise BookingAlreadyCancelledError(
                    f"Appointment '{clean_booking_id}' has been cancelled and cannot be rescheduled. Please book a new appointment."
                )

            old_slot = normalize_slot_iso(appt["slot_time"])
            if normalized_new_slot == old_slot:
                raise ValidationError(
                    "The new appointment time is the same as your current booking."
                )

            # Prevent duplicate active appointment for same patient at the new slot.
            dup_row = conn.execute(
                """
                SELECT booking_id FROM appointments
                WHERE phone = ? AND slot_time = ? AND status = 'Confirmed' AND booking_id != ?
                """,
                (appt["phone"], normalized_new_slot, clean_booking_id),
            ).fetchone()
            if dup_row is not None:
                raise DuplicateBookingError(
                    f"You already have another confirmed appointment ({dup_row['booking_id']}) at {format_slot_display(normalized_new_slot)}."
                )

            doctor_row = _find_doctor_row(conn, appt["doctor_name"])
            if doctor_row is None:
                raise DoctorNotFoundError(
                    f"Doctor '{appt['doctor_name']}' was not found in our hospital directory."
                )

            slots = [
                normalize_slot_iso(s)
                for s in _parse_slots_json(doctor_row["available_slots"])
            ]

            taken_row = conn.execute(
                """
                SELECT booking_id FROM appointments
                WHERE doctor_name = ? AND slot_time = ? AND status = 'Confirmed' AND booking_id != ?
                """,
                (doctor_row["name"], normalized_new_slot, clean_booking_id),
            ).fetchone()
            if taken_row is not None or normalized_new_slot not in slots:
                raise SlotUnavailableError(
                    f"The slot {format_slot_display(normalized_new_slot)} with {doctor_row['name']} is not available."
                )

            # Atomically reserve new slot and release old slot.
            slots.remove(normalized_new_slot)
            if old_slot not in slots:
                slots.append(old_slot)

            conn.execute(
                "UPDATE doctors SET available_slots = ? WHERE id = ?",
                (json.dumps(sorted(slots)), doctor_row["id"]),
            )
            conn.execute(
                "UPDATE appointments SET slot_time = ? WHERE booking_id = ?",
                (normalized_new_slot, clean_booking_id),
            )

            _record_audit_log(
                conn,
                booking_id=clean_booking_id,
                action="RESCHEDULED",
                details=(
                    f"Rescheduled {doctor_row['name']} from {old_slot} to {normalized_new_slot} "
                    f"(phone: {mask_phone(appt['phone'])})"
                ),
            )

            conn.execute("COMMIT")
            logger.info(
                "Appointment rescheduled: %s | %s -> %s",
                clean_booking_id,
                old_slot,
                normalized_new_slot,
            )
            return {
                "booking_id": clean_booking_id,
                "patient_name": appt["patient_name"],
                "phone_masked": mask_phone(appt["phone"]),
                "doctor_name": doctor_row["name"],
                "old_slot_time": old_slot,
                "old_slot_display": format_slot_display(old_slot),
                "slot_time": normalized_new_slot,
                "slot_display": format_slot_display(normalized_new_slot),
                "status": "Confirmed",
            }
        except (
            ValidationError,
            BookingNotFoundError,
            AuthorizationError,
            BookingAlreadyCancelledError,
            DuplicateBookingError,
            DoctorNotFoundError,
            SlotUnavailableError,
        ):
            conn.execute("ROLLBACK")
            raise
        except sqlite3.IntegrityError as exc:
            conn.execute("ROLLBACK")
            logger.warning("Integrity error during rescheduling: %s", exc)
            raise SlotUnavailableError(
                "The requested new slot was just reserved by another patient."
            ) from exc
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            logger.error("SQLite error during rescheduling: %s", exc)
            raise DatabaseError(
                "A database error occurred while rescheduling your appointment."
            ) from exc


def get_booking(
    booking_id: str,
    db_path: Optional[str] = None,
    verification_phone: Optional[str] = None,
) -> dict[str, Any]:
    """Retrieve appointment details by booking ID with optional phone verification."""
    clean_booking_id = validate_booking_id(booking_id)

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT booking_id, patient_name, phone, doctor_name, slot_time, status, created_at
            FROM appointments
            WHERE booking_id = ?
            """,
            (clean_booking_id,),
        ).fetchone()

    if row is None:
        raise BookingNotFoundError(
            f"No appointment found with booking ID '{clean_booking_id}'."
        )

    if verification_phone is not None and verification_phone.strip() != "":
        normalized_phone = validate_and_normalize_phone(verification_phone)
        if row["phone"] != normalized_phone:
            raise AuthorizationError(
                "The phone number provided does not match this booking ID."
            )

    return {
        "booking_id": row["booking_id"],
        "patient_name": row["patient_name"],
        "phone_masked": mask_phone(row["phone"]),
        "doctor_name": row["doctor_name"],
        "slot_time": row["slot_time"],
        "slot_display": format_slot_display(row["slot_time"]),
        "status": row["status"],
        "created_at": row["created_at"],
    }


def list_appointments(
    db_path: Optional[str] = None,
    booking_ids: Optional[list[str]] = None,
    mask_pii: bool = True,
) -> list[dict[str, Any]]:
    """List appointments from SQLite, masking sensitive data by default."""
    with get_connection(db_path) as conn:
        if booking_ids is not None:
            cleaned_ids = [b.strip().upper() for b in booking_ids if b and b.strip()]
            if not cleaned_ids:
                return []
            placeholders = ",".join("?" for _ in cleaned_ids)
            rows = conn.execute(
                f"""
                SELECT booking_id, patient_name, phone, doctor_name, slot_time, status, created_at
                FROM appointments
                WHERE booking_id IN ({placeholders})
                ORDER BY created_at DESC
                """,
                cleaned_ids,
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT booking_id, patient_name, phone, doctor_name, slot_time, status, created_at
                FROM appointments
                ORDER BY created_at DESC
                """
            ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {
            "booking_id": row["booking_id"],
            "patient_name": mask_patient_name(row["patient_name"])
            if mask_pii
            else row["patient_name"],
            "doctor_name": row["doctor_name"],
            "slot_time": row["slot_time"],
            "slot_display": format_slot_display(row["slot_time"]),
            "status": row["status"],
            "created_at": row["created_at"],
        }
        if not mask_pii:
            item["phone_masked"] = mask_phone(row["phone"])
        results.append(item)
    return results


def list_audit_logs(
    db_path: Optional[str] = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Retrieve recent audit trail entries."""
    safe_limit = max(1, min(int(limit), 500))
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, booking_id, action, timestamp, details
            FROM audit_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
    return [dict(row) for row in rows]


if __name__ == "__main__":
    path = init_db()
    print(f"Hospital database initialized at: {path}")
    doctors = list_doctors(db_path=path)
    for doc in doctors:
        slots_preview = ", ".join(s["display"] for s in doc["formatted_slots"])
        print(f"  - {doc['name']} ({doc['specialty']}): {slots_preview}")
