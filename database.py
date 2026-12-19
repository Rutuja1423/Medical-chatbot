"""SQLite persistence layer for MediBook AI.

Designed with parameterized queries, explicit BEGIN IMMEDIATE transactions,
idempotent schema migrations, and a repository-style interface that can later
be migrated to PostgreSQL.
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


# Rich profile defaults for the initial seeded hospital team.
_SEED_DOCTOR_PROFILES: dict[str, dict[str, Any]] = {
    "Dr. Sharma": {
        "specialty": "Cardiology",
        "designation": "Senior Consultant Cardiologist",
        "experience_years": 16,
        "description": (
            "Specializes in preventive cardiology, hypertension management, "
            "and comprehensive cardiac consultations."
        ),
        "avatar_initials": "DS",
        "slot_offsets": [(1, 10, 0), (2, 11, 30), (3, 15, 0)],
    },
    "Dr. Mehta": {
        "specialty": "Cardiology",
        "designation": "Interventional Cardiologist",
        "experience_years": 12,
        "description": (
            "Focuses on heart rhythm evaluation, diagnostic follow-ups, "
            "and evidence-based vascular care."
        ),
        "avatar_initials": "DM",
        "slot_offsets": [(1, 14, 0), (2, 16, 0), (4, 10, 30)],
    },
    "Dr. Iyer": {
        "specialty": "Dermatology",
        "designation": "Consultant Dermatologist",
        "experience_years": 10,
        "description": (
            "Experienced in clinical dermatology, skin allergy assessments, "
            "and routine dermatological check-ups."
        ),
        "avatar_initials": "DI",
        "slot_offsets": [(1, 11, 0), (2, 15, 30), (3, 10, 0)],
    },
    "Dr. Rao": {
        "specialty": "General",
        "designation": "Chief General Physician",
        "experience_years": 14,
        "description": (
            "Provides primary adult consultations, routine health evaluations, "
            "and coordinated specialist referrals."
        ),
        "avatar_initials": "DR",
        "slot_offsets": [(1, 9, 30), (1, 16, 30), (2, 10, 0)],
    },
}


def _default_db_path() -> str:
    return load_settings().resolved_database_path()


def _now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat(timespec="seconds")


def _compute_initials(name: str) -> str:
    parts = [p for p in str(name).replace(".", " ").split() if p]
    if not parts:
        return "DR"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return f"{parts[0][0]}{parts[-1][0]}".upper()


def _build_seed_slots(day_offsets_hours: list[tuple[int, int, int]]) -> list[str]:
    """Generate sorted ISO 8601 future appointment slots relative to today."""
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    slots: list[str] = []
    for days_ahead, hour, minute in day_offsets_hours:
        slot = today + timedelta(days=days_ahead, hours=hour, minutes=minute)
        slots.append(slot.isoformat(timespec="seconds"))
    return sorted(slots)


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
        (booking_id, action, _now_iso(), details),
    )


def _ensure_column(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_def: str,
) -> None:
    """Idempotently add a column to an existing SQLite table."""
    existing = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    }
    if column_name not in existing:
        conn.execute(
            f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def}"
        )


def init_db(db_path: Optional[str] = None) -> str:
    """Create tables, migrate legacy columns, create indexes, and seed doctors."""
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
                    available_slots TEXT NOT NULL,
                    designation TEXT NOT NULL DEFAULT '',
                    experience_years INTEGER NOT NULL DEFAULT 5,
                    description TEXT NOT NULL DEFAULT '',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    blocked_slots TEXT NOT NULL DEFAULT '[]',
                    avatar_initials TEXT NOT NULL DEFAULT ''
                )
                """
            )

            # Safe in-place migration for existing hospital.db files.
            _ensure_column(conn, "doctors", "designation", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(
                conn, "doctors", "experience_years", "INTEGER NOT NULL DEFAULT 5"
            )
            _ensure_column(conn, "doctors", "description", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "doctors", "is_active", "INTEGER NOT NULL DEFAULT 1")
            _ensure_column(
                conn, "doctors", "blocked_slots", "TEXT NOT NULL DEFAULT '[]'"
            )
            _ensure_column(
                conn, "doctors", "avatar_initials", "TEXT NOT NULL DEFAULT ''"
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
                "CREATE INDEX IF NOT EXISTS idx_doctors_active ON doctors (is_active)"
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

            # Idempotent doctor seeding + metadata backfill for existing DBs.
            for name, meta in _SEED_DOCTOR_PROFILES.items():
                slots = _build_seed_slots(meta["slot_offsets"])
                conn.execute(
                    """
                    INSERT OR IGNORE INTO doctors (
                        name, specialty, available_slots, designation,
                        experience_years, description, is_active,
                        blocked_slots, avatar_initials
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 1, '[]', ?)
                    """,
                    (
                        name,
                        meta["specialty"],
                        json.dumps(slots),
                        meta["designation"],
                        meta["experience_years"],
                        meta["description"],
                        meta["avatar_initials"],
                    ),
                )
                # Backfill blank metadata on migrated rows without overwriting staff edits.
                conn.execute(
                    """
                    UPDATE doctors
                    SET designation = CASE WHEN TRIM(designation) = '' THEN ? ELSE designation END,
                        description = CASE WHEN TRIM(description) = '' THEN ? ELSE description END,
                        avatar_initials = CASE WHEN TRIM(avatar_initials) = '' THEN ? ELSE avatar_initials END
                    WHERE name = ?
                    """,
                    (
                        meta["designation"],
                        meta["description"],
                        meta["avatar_initials"],
                        name,
                    ),
                )
                # Update default experience for seeded doctors if still unset.
                conn.execute(
                    """
                    UPDATE doctors
                    SET experience_years = ?
                    WHERE name = ? AND experience_years = 5
                    """,
                    (meta["experience_years"], name),
                )

            conn.execute("COMMIT")
            logger.info("Database initialized successfully at %s", resolved)
            return resolved
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            logger.error("Failed to initialize database: %s", exc)
            raise DatabaseError("Database initialization failed.") from exc


def _parse_slots_json(raw_slots: Optional[str]) -> list[str]:
    """Safely deserialize a JSON text list of ISO slot strings."""
    if not raw_slots:
        return []
    try:
        data = json.loads(raw_slots)
        if isinstance(data, list):
            return [str(item) for item in data]
    except (json.JSONDecodeError, TypeError):
        logger.warning("Malformed slot JSON encountered in doctors table.")
    return []


def _find_doctor_row(
    conn: sqlite3.Connection, doctor_name: str
) -> Optional[sqlite3.Row]:
    """Look up a doctor row case-insensitively by full or trimmed name."""
    cleaned = doctor_name.strip()
    row = conn.execute(
        "SELECT * FROM doctors WHERE LOWER(name) = LOWER(?)",
        (cleaned,),
    ).fetchone()
    if row is not None:
        return row

    if not cleaned.lower().startswith("dr"):
        row = conn.execute(
            "SELECT * FROM doctors WHERE LOWER(name) = LOWER(?)",
            (f"Dr. {cleaned}",),
        ).fetchone()
    return row


def _row_to_doctor_dict(
    row: sqlite3.Row,
    include_past: bool = False,
) -> dict[str, Any]:
    """Convert a doctors table row into a rich API/UI dictionary."""
    now = datetime.now().replace(tzinfo=None)
    raw_slots = _parse_slots_json(row["available_slots"])
    raw_blocked = _parse_slots_json(row["blocked_slots"])

    filtered_slots: list[str] = []
    for slot in sorted(set(raw_slots)):
        try:
            slot_dt = parse_slot_datetime(slot)
            if include_past or slot_dt > now:
                filtered_slots.append(normalize_slot_iso(slot))
        except ValidationError:
            continue

    normalized_blocked: list[str] = []
    for slot in sorted(set(raw_blocked)):
        try:
            normalized_blocked.append(normalize_slot_iso(slot))
        except ValidationError:
            continue

    name = row["name"]
    initials = (row["avatar_initials"] or "").strip() or _compute_initials(name)
    designation = (row["designation"] or "").strip() or f"{row['specialty']} Specialist"
    description = (row["description"] or "").strip() or (
        f"Available for {row['specialty'].lower()} consultations and follow-up visits."
    )

    return {
        "id": row["id"],
        "name": name,
        "specialty": row["specialty"],
        "designation": designation,
        "experience_years": int(row["experience_years"] or 0),
        "description": description,
        "is_active": bool(row["is_active"]),
        "avatar_initials": initials,
        "available_slots": filtered_slots,
        "blocked_slots": normalized_blocked,
        "formatted_slots": [
            {"iso": s, "display": format_slot_display(s)}
            for s in filtered_slots
        ],
    }


def list_doctors(
    specialty: str = "",
    db_path: Optional[str] = None,
    include_past: bool = False,
    active_only: bool = True,
) -> list[dict[str, Any]]:
    """Retrieve doctors and their available appointment slots from SQLite."""
    query = (specialty or "").strip()
    is_general = query.lower() in {"", "all", "any", "everything"}

    conditions: list[str] = []
    params: list[Any] = []

    if active_only:
        conditions.append("is_active = 1")
    if not is_general:
        conditions.append("(LOWER(specialty) LIKE LOWER(?) OR LOWER(name) LIKE LOWER(?))")
        params.extend([f"%{query}%", f"%{query}%"])

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"SELECT * FROM doctors {where_clause} ORDER BY specialty, name"

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()

    return [_row_to_doctor_dict(row, include_past=include_past) for row in rows]


def get_specialties(
    db_path: Optional[str] = None,
    active_only: bool = True,
) -> list[str]:
    """Return a sorted list of distinct hospital specialties."""
    sql = (
        "SELECT DISTINCT specialty FROM doctors WHERE is_active = 1 ORDER BY specialty"
        if active_only
        else "SELECT DISTINCT specialty FROM doctors ORDER BY specialty"
    )
    with get_connection(db_path) as conn:
        rows = conn.execute(sql).fetchall()
    return [row["specialty"] for row in rows]


def add_doctor(
    name: str,
    specialty: str,
    designation: str = "",
    experience_years: int = 5,
    description: str = "",
    initial_slots: Optional[list[str]] = None,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Add a new doctor profile to the hospital directory (staff action)."""
    clean_name = " ".join((name or "").strip().split())
    clean_spec = " ".join((specialty or "").strip().split())
    if not clean_name or len(clean_name) < 2:
        raise ValidationError("Doctor name must be at least 2 characters long.")
    if not clean_spec:
        raise ValidationError("Medical specialization cannot be empty.")

    try:
        exp = int(experience_years)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Experience years must be a valid whole number.") from exc
    if exp < 0 or exp > 70:
        raise ValidationError("Experience years must be between 0 and 70.")

    normalized_slots: list[str] = []
    for raw in initial_slots or []:
        if raw and str(raw).strip():
            normalized_slots.append(validate_future_slot(str(raw).strip()))
    normalized_slots = sorted(set(normalized_slots))

    clean_desig = " ".join((designation or "").strip().split()) or f"{clean_spec} Specialist"
    clean_desc = " ".join((description or "").strip().split())
    initials = _compute_initials(clean_name)

    with get_connection(db_path) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")
            if _find_doctor_row(conn, clean_name) is not None:
                raise ValidationError(f"Doctor '{clean_name}' already exists in the directory.")

            cursor = conn.execute(
                """
                INSERT INTO doctors (
                    name, specialty, available_slots, designation,
                    experience_years, description, is_active,
                    blocked_slots, avatar_initials
                )
                VALUES (?, ?, ?, ?, ?, ?, 1, '[]', ?)
                """,
                (
                    clean_name,
                    clean_spec,
                    json.dumps(normalized_slots),
                    clean_desig,
                    exp,
                    clean_desc,
                    initials,
                ),
            )
            doc_id = cursor.lastrowid
            _record_audit_log(
                conn,
                booking_id=None,
                action="DOCTOR_ADDED",
                details=f"Added doctor {clean_name} ({clean_spec}, {exp} yrs exp)",
            )
            row = conn.execute("SELECT * FROM doctors WHERE id = ?", (doc_id,)).fetchone()
            conn.execute("COMMIT")
            return _row_to_doctor_dict(row)
        except (ValidationError,):
            conn.execute("ROLLBACK")
            raise
        except sqlite3.IntegrityError as exc:
            conn.execute("ROLLBACK")
            raise ValidationError(f"Doctor '{clean_name}' already exists.") from exc
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            logger.error("SQLite error adding doctor: %s", exc)
            raise DatabaseError("Unable to add doctor right now.") from exc


def update_doctor(
    doctor_id: int,
    name: str,
    specialty: str,
    designation: str,
    experience_years: int,
    description: str,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Update doctor metadata while preserving existing appointments and slots."""
    clean_name = " ".join((name or "").strip().split())
    clean_spec = " ".join((specialty or "").strip().split())
    clean_desig = " ".join((designation or "").strip().split())
    clean_desc = " ".join((description or "").strip().split())

    if not clean_name or len(clean_name) < 2:
        raise ValidationError("Doctor name must be at least 2 characters long.")
    if not clean_spec:
        raise ValidationError("Medical specialization cannot be empty.")

    try:
        exp = int(experience_years)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Experience years must be a valid whole number.") from exc
    if exp < 0 or exp > 70:
        raise ValidationError("Experience years must be between 0 and 70.")

    initials = _compute_initials(clean_name)

    with get_connection(db_path) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM doctors WHERE id = ?", (doctor_id,)
            ).fetchone()
            if existing is None:
                raise DoctorNotFoundError("Doctor not found.")

            old_name = existing["name"]
            if old_name.lower() != clean_name.lower():
                dup = conn.execute(
                    "SELECT id FROM doctors WHERE LOWER(name) = LOWER(?) AND id != ?",
                    (clean_name, doctor_id),
                ).fetchone()
                if dup is not None:
                    raise ValidationError(f"Another doctor named '{clean_name}' already exists.")

            conn.execute(
                """
                UPDATE doctors
                SET name = ?, specialty = ?, designation = ?,
                    experience_years = ?, description = ?, avatar_initials = ?
                WHERE id = ?
                """,
                (
                    clean_name,
                    clean_spec,
                    clean_desig,
                    exp,
                    clean_desc,
                    initials,
                    doctor_id,
                ),
            )
            if old_name != clean_name:
                conn.execute(
                    "UPDATE appointments SET doctor_name = ? WHERE doctor_name = ?",
                    (clean_name, old_name),
                )

            _record_audit_log(
                conn,
                booking_id=None,
                action="DOCTOR_UPDATED",
                details=f"Updated doctor profile: {clean_name} ({clean_spec}, {exp} yrs exp)",
            )
            updated = conn.execute(
                "SELECT * FROM doctors WHERE id = ?", (doctor_id,)
            ).fetchone()
            conn.execute("COMMIT")
            return _row_to_doctor_dict(updated)
        except (ValidationError, DoctorNotFoundError):
            conn.execute("ROLLBACK")
            raise
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            logger.error("SQLite error updating doctor: %s", exc)
            raise DatabaseError("Unable to update doctor information.") from exc


def set_doctor_active(
    doctor_id: int,
    is_active: bool,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Activate or deactivate a doctor without deleting historical appointments."""
    with get_connection(db_path) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM doctors WHERE id = ?", (doctor_id,)
            ).fetchone()
            if existing is None:
                raise DoctorNotFoundError("Doctor not found.")

            flag = 1 if is_active else 0
            conn.execute(
                "UPDATE doctors SET is_active = ? WHERE id = ?",
                (flag, doctor_id),
            )
            state_label = "activated" if is_active else "deactivated"
            _record_audit_log(
                conn,
                booking_id=None,
                action="DOCTOR_STATUS_CHANGED",
                details=f"Doctor {existing['name']} {state_label}",
            )
            updated = conn.execute(
                "SELECT * FROM doctors WHERE id = ?", (doctor_id,)
            ).fetchone()
            conn.execute("COMMIT")
            return _row_to_doctor_dict(updated)
        except DoctorNotFoundError:
            conn.execute("ROLLBACK")
            raise
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            logger.error("SQLite error changing doctor status: %s", exc)
            raise DatabaseError("Unable to update doctor status.") from exc


def add_doctor_slot(
    doctor_id: int,
    slot_time: str,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Add a new future available appointment slot for a doctor."""
    normalized = validate_future_slot(slot_time)

    with get_connection(db_path) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM doctors WHERE id = ?", (doctor_id,)).fetchone()
            if row is None:
                raise DoctorNotFoundError("Doctor not found.")

            taken = conn.execute(
                """
                SELECT booking_id FROM appointments
                WHERE doctor_name = ? AND slot_time = ? AND status = 'Confirmed'
                """,
                (row["name"], normalized),
            ).fetchone()
            if taken is not None:
                raise SlotUnavailableError(
                    f"Slot {format_slot_display(normalized)} is already booked ({taken['booking_id']})."
                )

            available = [normalize_slot_iso(s) for s in _parse_slots_json(row["available_slots"])]
            blocked = [normalize_slot_iso(s) for s in _parse_slots_json(row["blocked_slots"])]

            if normalized in available:
                raise ValidationError(
                    f"Slot {format_slot_display(normalized)} is already in {row['name']}'s schedule."
                )
            if normalized in blocked:
                blocked.remove(normalized)

            available.append(normalized)
            conn.execute(
                "UPDATE doctors SET available_slots = ?, blocked_slots = ? WHERE id = ?",
                (json.dumps(sorted(set(available))), json.dumps(sorted(set(blocked))), doctor_id),
            )
            _record_audit_log(
                conn,
                booking_id=None,
                action="SLOT_ADDED",
                details=f"Added slot {normalized} for {row['name']}",
            )
            updated = conn.execute("SELECT * FROM doctors WHERE id = ?", (doctor_id,)).fetchone()
            conn.execute("COMMIT")
            return _row_to_doctor_dict(updated)
        except (ValidationError, DoctorNotFoundError, SlotUnavailableError):
            conn.execute("ROLLBACK")
            raise
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            logger.error("SQLite error adding slot: %s", exc)
            raise DatabaseError("Unable to add appointment slot.") from exc


def update_doctor_slot(
    doctor_id: int,
    old_slot_time: str,
    new_slot_time: str,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Update an unbooked available slot to a new future timestamp."""
    norm_old = normalize_slot_iso(old_slot_time)
    norm_new = validate_future_slot(new_slot_time)
    if norm_old == norm_new:
        raise ValidationError("The new slot time must be different from the current slot.")

    with get_connection(db_path) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM doctors WHERE id = ?", (doctor_id,)).fetchone()
            if row is None:
                raise DoctorNotFoundError("Doctor not found.")

            # Prevent mutating any slot that has an active booking.
            booked_old = conn.execute(
                """
                SELECT booking_id FROM appointments
                WHERE doctor_name = ? AND slot_time = ? AND status = 'Confirmed'
                """,
                (row["name"], norm_old),
            ).fetchone()
            if booked_old is not None:
                raise SlotUnavailableError(
                    "Cannot edit a slot that already has a confirmed booking. Reschedule the appointment instead."
                )

            booked_new = conn.execute(
                """
                SELECT booking_id FROM appointments
                WHERE doctor_name = ? AND slot_time = ? AND status = 'Confirmed'
                """,
                (row["name"], norm_new),
            ).fetchone()
            if booked_new is not None:
                raise SlotUnavailableError(
                    f"Target slot {format_slot_display(norm_new)} is already booked."
                )

            available = [normalize_slot_iso(s) for s in _parse_slots_json(row["available_slots"])]
            blocked = [normalize_slot_iso(s) for s in _parse_slots_json(row["blocked_slots"])]
            if norm_old not in available:
                raise SlotUnavailableError("Selected slot is not in available slots.")
            if norm_new in available:
                raise ValidationError("Target slot already exists in available slots.")

            available.remove(norm_old)
            available.append(norm_new)
            if norm_new in blocked:
                blocked.remove(norm_new)

            conn.execute(
                "UPDATE doctors SET available_slots = ?, blocked_slots = ? WHERE id = ?",
                (json.dumps(sorted(set(available))), json.dumps(sorted(set(blocked))), doctor_id),
            )
            _record_audit_log(
                conn,
                booking_id=None,
                action="SLOT_UPDATED",
                details=f"Updated slot for {row['name']}: {norm_old} -> {norm_new}",
            )
            updated = conn.execute("SELECT * FROM doctors WHERE id = ?", (doctor_id,)).fetchone()
            conn.execute("COMMIT")
            return _row_to_doctor_dict(updated)
        except (ValidationError, DoctorNotFoundError, SlotUnavailableError):
            conn.execute("ROLLBACK")
            raise
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            logger.error("SQLite error updating slot: %s", exc)
            raise DatabaseError("Unable to update appointment slot.") from exc


def block_doctor_slot(
    doctor_id: int,
    slot_time: str,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Block an available slot so patients cannot book it (protects booked slots)."""
    normalized = normalize_slot_iso(slot_time)

    with get_connection(db_path) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM doctors WHERE id = ?", (doctor_id,)).fetchone()
            if row is None:
                raise DoctorNotFoundError("Doctor not found.")

            booked = conn.execute(
                """
                SELECT booking_id FROM appointments
                WHERE doctor_name = ? AND slot_time = ? AND status = 'Confirmed'
                """,
                (row["name"], normalized),
            ).fetchone()
            if booked is not None:
                raise SlotUnavailableError(
                    "This slot has a confirmed appointment and cannot be blocked directly."
                )

            available = [normalize_slot_iso(s) for s in _parse_slots_json(row["available_slots"])]
            blocked = [normalize_slot_iso(s) for s in _parse_slots_json(row["blocked_slots"])]
            if normalized not in available:
                raise SlotUnavailableError("Slot is not currently available to block.")

            available.remove(normalized)
            if normalized not in blocked:
                blocked.append(normalized)

            conn.execute(
                "UPDATE doctors SET available_slots = ?, blocked_slots = ? WHERE id = ?",
                (json.dumps(sorted(set(available))), json.dumps(sorted(set(blocked))), doctor_id),
            )
            _record_audit_log(
                conn,
                booking_id=None,
                action="SLOT_BLOCKED",
                details=f"Blocked slot {normalized} for {row['name']}",
            )
            updated = conn.execute("SELECT * FROM doctors WHERE id = ?", (doctor_id,)).fetchone()
            conn.execute("COMMIT")
            return _row_to_doctor_dict(updated)
        except (ValidationError, DoctorNotFoundError, SlotUnavailableError):
            conn.execute("ROLLBACK")
            raise
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            logger.error("SQLite error blocking slot: %s", exc)
            raise DatabaseError("Unable to block appointment slot.") from exc


def unblock_doctor_slot(
    doctor_id: int,
    slot_time: str,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Re-open a previously blocked future slot (never overrides booked slots)."""
    normalized = validate_future_slot(slot_time)

    with get_connection(db_path) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM doctors WHERE id = ?", (doctor_id,)).fetchone()
            if row is None:
                raise DoctorNotFoundError("Doctor not found.")

            booked = conn.execute(
                """
                SELECT booking_id FROM appointments
                WHERE doctor_name = ? AND slot_time = ? AND status = 'Confirmed'
                """,
                (row["name"], normalized),
            ).fetchone()
            if booked is not None:
                raise SlotUnavailableError(
                    "Cannot reopen this slot because it already has a confirmed booking."
                )

            available = [normalize_slot_iso(s) for s in _parse_slots_json(row["available_slots"])]
            blocked = [normalize_slot_iso(s) for s in _parse_slots_json(row["blocked_slots"])]
            if normalized not in blocked:
                raise SlotUnavailableError("Slot is not in blocked slots.")

            blocked.remove(normalized)
            if normalized not in available:
                available.append(normalized)

            conn.execute(
                "UPDATE doctors SET available_slots = ?, blocked_slots = ? WHERE id = ?",
                (json.dumps(sorted(set(available))), json.dumps(sorted(set(blocked))), doctor_id),
            )
            _record_audit_log(
                conn,
                booking_id=None,
                action="SLOT_UNBLOCKED",
                details=f"Reopened blocked slot {normalized} for {row['name']}",
            )
            updated = conn.execute("SELECT * FROM doctors WHERE id = ?", (doctor_id,)).fetchone()
            conn.execute("COMMIT")
            return _row_to_doctor_dict(updated)
        except (ValidationError, DoctorNotFoundError, SlotUnavailableError):
            conn.execute("ROLLBACK")
            raise
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            logger.error("SQLite error unblocking slot: %s", exc)
            raise DatabaseError("Unable to unblock appointment slot.") from exc


def get_booked_slots_for_doctor(
    doctor_name: str,
    db_path: Optional[str] = None,
) -> list[dict[str, str]]:
    """Return confirmed active appointment slots for a given doctor (PII-free)."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT booking_id, slot_time, status
            FROM appointments
            WHERE LOWER(doctor_name) = LOWER(?) AND status = 'Confirmed'
            ORDER BY slot_time ASC
            """,
            (doctor_name.strip(),),
        ).fetchall()
    return [
        {
            "booking_id": row["booking_id"],
            "slot_time": row["slot_time"],
            "slot_display": format_slot_display(row["slot_time"]),
            "status": row["status"],
        }
        for row in rows
    ]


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
            if not bool(doctor_row["is_active"]):
                raise SlotUnavailableError(
                    f"{doctor_row['name']} is currently unavailable for new bookings."
                )

            canonical_doctor = doctor_row["name"]
            slots = _parse_slots_json(doctor_row["available_slots"])
            normalized_available = [normalize_slot_iso(s) for s in slots]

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

            normalized_available.remove(normalized_slot)
            conn.execute(
                "UPDATE doctors SET available_slots = ? WHERE id = ?",
                (json.dumps(sorted(normalized_available)), doctor_row["id"]),
            )

            booking_id = generate_booking_id()
            while (
                conn.execute(
                    "SELECT 1 FROM appointments WHERE booking_id = ?",
                    (booking_id,),
                ).fetchone()
                is not None
            ):
                booking_id = generate_booking_id()

            created_at = _now_iso()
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
            raise DatabaseError(
                "A database error occurred while booking your appointment."
            ) from exc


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

            doctor_row = _find_doctor_row(conn, appt["doctor_name"])
            if doctor_row is not None:
                slots = [
                    normalize_slot_iso(s)
                    for s in _parse_slots_json(doctor_row["available_slots"])
                ]
                blocked = [
                    normalize_slot_iso(s)
                    for s in _parse_slots_json(doctor_row["blocked_slots"])
                ]
                restored_slot = normalize_slot_iso(appt["slot_time"])
                if restored_slot not in slots and restored_slot not in blocked:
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
            blocked = [
                normalize_slot_iso(s)
                for s in _parse_slots_json(doctor_row["blocked_slots"])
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

            slots.remove(normalized_new_slot)
            if old_slot not in slots and old_slot not in blocked:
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
            SELECT a.booking_id, a.patient_name, a.phone, a.doctor_name,
                   a.slot_time, a.status, a.created_at,
                   COALESCE(d.specialty, 'General') AS specialty
            FROM appointments a
            LEFT JOIN doctors d ON LOWER(d.name) = LOWER(a.doctor_name)
            WHERE a.booking_id = ?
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
        "specialty": row["specialty"],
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
    """List appointments from SQLite with specialization, masking sensitive data by default."""
    with get_connection(db_path) as conn:
        if booking_ids is not None:
            cleaned_ids = [b.strip().upper() for b in booking_ids if b and b.strip()]
            if not cleaned_ids:
                return []
            placeholders = ",".join("?" for _ in cleaned_ids)
            rows = conn.execute(
                f"""
                SELECT a.booking_id, a.patient_name, a.phone, a.doctor_name,
                       a.slot_time, a.status, a.created_at,
                       COALESCE(d.specialty, 'General') AS specialty
                FROM appointments a
                LEFT JOIN doctors d ON LOWER(d.name) = LOWER(a.doctor_name)
                WHERE a.booking_id IN ({placeholders})
                ORDER BY a.created_at DESC
                """,
                cleaned_ids,
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT a.booking_id, a.patient_name, a.phone, a.doctor_name,
                       a.slot_time, a.status, a.created_at,
                       COALESCE(d.specialty, 'General') AS specialty
                FROM appointments a
                LEFT JOIN doctors d ON LOWER(d.name) = LOWER(a.doctor_name)
                ORDER BY a.created_at DESC
                """
            ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        dt = parse_slot_datetime(row["slot_time"])
        item: dict[str, Any] = {
            "booking_id": row["booking_id"],
            "patient_name": mask_patient_name(row["patient_name"])
            if mask_pii
            else row["patient_name"],
            "doctor_name": row["doctor_name"],
            "specialty": row["specialty"],
            "slot_time": row["slot_time"],
            "appointment_date": dt.strftime("%Y-%m-%d"),
            "appointment_time": dt.strftime("%I:%M %p").lstrip("0"),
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
        print(
            f"  - {doc['name']} ({doc['specialty']}, {doc['experience_years']} yrs): {slots_preview}"
        )
