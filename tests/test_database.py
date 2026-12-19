"""Unit tests for SQLite persistence, transactions, concurrency, and rollback."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from database import (
    AuthorizationError,
    BookingAlreadyCancelledError,
    BookingNotFoundError,
    DatabaseError,
    DoctorNotFoundError,
    DuplicateBookingError,
    SlotUnavailableError,
    add_doctor,
    add_doctor_slot,
    block_doctor_slot,
    book_appointment,
    cancel_appointment,
    get_booking,
    get_connection,
    init_db,
    list_audit_logs,
    list_doctors,
    reschedule_appointment,
    set_doctor_active,
    unblock_doctor_slot,
    update_doctor,
    update_doctor_slot,
)
from validation import ValidationError


@pytest.fixture()
def temp_db(tmp_path: Path) -> str:
    db_file = str(tmp_path / "test_hospital.db")
    init_db(db_file)
    return db_file


def test_init_db_idempotent_seeding(temp_db: str) -> None:
    # Calling init_db repeatedly must not duplicate seeded doctors.
    init_db(temp_db)
    init_db(temp_db)
    doctors = list_doctors(db_path=temp_db)
    names = [d["name"] for d in doctors]
    assert len(doctors) == 4
    assert set(names) == {"Dr. Sharma", "Dr. Mehta", "Dr. Iyer", "Dr. Rao"}
    for doc in doctors:
        assert 2 <= len(doc["available_slots"]) <= 3


def test_specialty_search(temp_db: str) -> None:
    cardio = list_doctors(specialty="Cardiology", db_path=temp_db)
    assert {d["name"] for d in cardio} == {"Dr. Sharma", "Dr. Mehta"}

    derm = list_doctors(specialty="derm", db_path=temp_db)
    assert [d["name"] for d in derm] == ["Dr. Iyer"]

    none_found = list_doctors(specialty="Oncology", db_path=temp_db)
    assert none_found == []


def test_book_cancel_and_restore_slot(temp_db: str) -> None:
    doctor = list_doctors(specialty="Cardiology", db_path=temp_db)[0]
    chosen_slot = doctor["available_slots"][0]

    booking = book_appointment(
        patient_name="Priya Nair",
        phone="9876543210",
        doctor_name=doctor["name"],
        slot_time=chosen_slot,
        db_path=temp_db,
    )
    assert booking["booking_id"].startswith("MED-")
    assert booking["status"] == "Confirmed"
    assert booking["phone_masked"] == "+91 ******3210"

    # Slot should be removed from live availability.
    after_book = list_doctors(specialty=doctor["name"], db_path=temp_db)[0]
    assert chosen_slot not in after_book["available_slots"]

    # Audit log must exist and must NOT contain full phone number.
    logs = list_audit_logs(db_path=temp_db)
    assert any(log["action"] == "BOOKED" and log["booking_id"] == booking["booking_id"] for log in logs)
    assert all("9876543210" not in (log["details"] or "") for log in logs)

    # Cancel and verify slot is restored.
    cancelled = cancel_appointment(
        booking_id=booking["booking_id"],
        db_path=temp_db,
        verification_phone="+91 98765 43210",
    )
    assert cancelled["status"] == "Cancelled"

    after_cancel = list_doctors(specialty=doctor["name"], db_path=temp_db)[0]
    assert chosen_slot in after_cancel["available_slots"]

    # Repeated cancellation must be rejected.
    with pytest.raises(BookingAlreadyCancelledError):
        cancel_appointment(booking_id=booking["booking_id"], db_path=temp_db)


def test_duplicate_and_double_booking_prevention(temp_db: str) -> None:
    doctors = list_doctors(db_path=temp_db)
    doc_a = doctors[0]
    slot_a = doc_a["available_slots"][0]

    book_appointment(
        patient_name="Rohan Verma",
        phone="9876500001",
        doctor_name=doc_a["name"],
        slot_time=slot_a,
        db_path=temp_db,
    )

    # Same patient, same slot -> duplicate booking error.
    with pytest.raises(DuplicateBookingError):
        book_appointment(
            patient_name="Rohan Verma",
            phone="+919876500001",
            doctor_name=doc_a["name"],
            slot_time=slot_a,
            db_path=temp_db,
        )

    # Different patient, same doctor & slot -> slot unavailable / double booking blocked.
    with pytest.raises(SlotUnavailableError):
        book_appointment(
            patient_name="Ananya Gupta",
            phone="9876500002",
            doctor_name=doc_a["name"],
            slot_time=slot_a,
            db_path=temp_db,
        )


def test_concurrent_double_booking_only_one_succeeds(temp_db: str) -> None:
    doc = list_doctors(specialty="Dermatology", db_path=temp_db)[0]
    target_slot = doc["available_slots"][0]

    def attempt(idx: int) -> str:
        try:
            book_appointment(
                patient_name=f"Patient {chr(65 + idx)}",
                phone=f"987650001{idx}",
                doctor_name=doc["name"],
                slot_time=target_slot,
                db_path=temp_db,
            )
            return "booked"
        except SlotUnavailableError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(attempt, range(4)))

    assert outcomes.count("booked") == 1
    assert outcomes.count("rejected") == 3


def test_reschedule_booking_atomically(temp_db: str) -> None:
    doc = list_doctors(specialty="General", db_path=temp_db)[0]
    old_slot = doc["available_slots"][0]
    new_slot = doc["available_slots"][1]

    booking = book_appointment(
        patient_name="Kavita Rao",
        phone="9123456789",
        doctor_name=doc["name"],
        slot_time=old_slot,
        db_path=temp_db,
    )

    updated = reschedule_appointment(
        booking_id=booking["booking_id"],
        new_slot_time=new_slot,
        db_path=temp_db,
        verification_phone="9123456789",
    )
    assert updated["old_slot_time"] == old_slot
    assert updated["slot_time"] == new_slot
    assert updated["status"] == "Confirmed"

    refreshed = list_doctors(specialty="General", db_path=temp_db)[0]
    assert old_slot in refreshed["available_slots"]
    assert new_slot not in refreshed["available_slots"]


def test_invalid_inputs_and_authorization_errors(temp_db: str) -> None:
    past_slot = (datetime.now() - timedelta(days=2)).isoformat(timespec="seconds")
    doc = list_doctors(specialty="Cardiology", db_path=temp_db)[0]

    with pytest.raises(ValidationError):
        book_appointment("Test User", "12345", doc["name"], doc["available_slots"][0], db_path=temp_db)

    with pytest.raises(ValidationError):
        book_appointment("Test User", "9876543210", doc["name"], past_slot, db_path=temp_db)

    with pytest.raises(DoctorNotFoundError):
        book_appointment("Test User", "9876543210", "Dr. Unknown", doc["available_slots"][0], db_path=temp_db)

    with pytest.raises(BookingNotFoundError):
        get_booking("MED-DEADBEEF", db_path=temp_db)

    booking = book_appointment(
        "Meera Iyer",
        "9988776655",
        doc["name"],
        doc["available_slots"][0],
        db_path=temp_db,
    )
    with pytest.raises(AuthorizationError):
        get_booking(booking["booking_id"], db_path=temp_db, verification_phone="9988776600")
    with pytest.raises(AuthorizationError):
        cancel_appointment(booking["booking_id"], db_path=temp_db, verification_phone="9988776600")


def test_transaction_rollback_preserves_slot_on_audit_failure(temp_db: str) -> None:
    doc = list_doctors(specialty="Dermatology", db_path=temp_db)[0]
    slot = doc["available_slots"][0]

    # Simulate a mid-transaction SQLite error during audit log insertion.
    with patch("database._record_audit_log", side_effect=sqlite3.OperationalError("simulated disk error")):
        with pytest.raises(DatabaseError):
            book_appointment(
                patient_name="Rollback Test",
                phone="9876543299",
                doctor_name=doc["name"],
                slot_time=slot,
                db_path=temp_db,
            )

    # Verify BOTH the slot update and appointment insert were rolled back.
    after = list_doctors(specialty="Dermatology", db_path=temp_db)[0]
    assert slot in after["available_slots"]

    with get_connection(temp_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
    assert count == 0


def test_doctor_insert_and_retrieval_via_sql(temp_db: str) -> None:
    future_slot = (datetime.now() + timedelta(days=5)).replace(hour=11, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")
    with get_connection(temp_db) as conn:
        conn.execute(
            "INSERT INTO doctors (name, specialty, available_slots) VALUES (?, ?, ?)",
            ("Dr. Menon", "Neurology", json.dumps([future_slot])),
        )
    neuro = list_doctors(specialty="Neurology", db_path=temp_db)
    assert len(neuro) == 1
    assert neuro[0]["name"] == "Dr. Menon"
    assert neuro[0]["available_slots"] == [future_slot]


def test_staff_doctor_and_slot_management_protects_booked_slots(temp_db: str) -> None:
    extra_slot = (datetime.now() + timedelta(days=6)).replace(hour=10, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")
    alt_slot = (datetime.now() + timedelta(days=6)).replace(hour=14, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")

    # Add doctor with initial slot.
    created = add_doctor(
        name="Dr. Kapoor",
        specialty="Orthopedics",
        designation="Senior Orthopedic Surgeon",
        experience_years=15,
        description="Joint and sports injury specialist.",
        initial_slots=[extra_slot],
        db_path=temp_db,
    )
    doc_id = created["id"]

    # Edit doctor metadata.
    updated = update_doctor(
        doctor_id=doc_id,
        name="Dr. Kapoor",
        specialty="Orthopedics",
        designation="Head of Orthopedics",
        experience_years=18,
        description="Lead orthopedic consultant.",
        db_path=temp_db,
    )
    assert updated["experience_years"] == 18
    assert updated["designation"] == "Head of Orthopedics"

    # Add second slot, block it, reopen it.
    add_doctor_slot(doc_id, alt_slot, db_path=temp_db)
    blocked = block_doctor_slot(doc_id, alt_slot, db_path=temp_db)
    assert alt_slot not in blocked["available_slots"]
    assert alt_slot in blocked["blocked_slots"]

    reopened = unblock_doctor_slot(doc_id, alt_slot, db_path=temp_db)
    assert alt_slot in reopened["available_slots"]
    assert alt_slot not in reopened["blocked_slots"]

    # Book first slot, then verify staff cannot edit or block it directly.
    book_appointment(
        patient_name="Arjun Verma",
        phone="9876543210",
        doctor_name="Dr. Kapoor",
        slot_time=extra_slot,
        db_path=temp_db,
    )
    with pytest.raises(SlotUnavailableError):
        block_doctor_slot(doc_id, extra_slot, db_path=temp_db)
    with pytest.raises(SlotUnavailableError):
        update_doctor_slot(
            doc_id,
            extra_slot,
            (datetime.now() + timedelta(days=7)).replace(hour=10, minute=0, second=0, microsecond=0).isoformat(timespec="seconds"),
            db_path=temp_db,
        )

    # Deactivate doctor -> hidden from active patient search, retained for staff.
    set_doctor_active(doc_id, False, db_path=temp_db)
    assert list_doctors(specialty="Orthopedics", db_path=temp_db, active_only=True) == []
    assert len(list_doctors(specialty="Orthopedics", db_path=temp_db, active_only=False)) == 1

    # Verify audit trail captured staff operations.
    actions = {log["action"] for log in list_audit_logs(db_path=temp_db)}
    assert {
        "DOCTOR_ADDED",
        "DOCTOR_UPDATED",
        "SLOT_ADDED",
        "SLOT_BLOCKED",
        "SLOT_UNBLOCKED",
        "DOCTOR_STATUS_CHANGED",
        "BOOKED",
    }.issubset(actions)


def test_legacy_database_migration_preserves_existing_rows(tmp_path: Path) -> None:
    legacy_db = str(tmp_path / "legacy.db")
    future_slot = (datetime.now() + timedelta(days=3)).replace(hour=11, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")
    with sqlite3.connect(legacy_db) as conn:
        conn.execute(
            "CREATE TABLE doctors (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, specialty TEXT NOT NULL, available_slots TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO doctors (name, specialty, available_slots) VALUES (?, ?, ?)",
            ("Dr. Sharma", "Cardiology", json.dumps([future_slot])),
        )
        conn.commit()

    # Running init_db migrates the legacy schema safely without wiping Dr. Sharma's slot.
    init_db(legacy_db)
    sharma = list_doctors(specialty="Dr. Sharma", db_path=legacy_db)[0]
    assert sharma["available_slots"] == [future_slot]
    assert sharma["designation"] == "Senior Consultant Cardiologist"
    assert sharma["experience_years"] == 16
    assert sharma["is_active"] is True
