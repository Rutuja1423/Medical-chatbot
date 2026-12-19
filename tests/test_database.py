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
    book_appointment,
    cancel_appointment,
    get_booking,
    get_connection,
    init_db,
    list_audit_logs,
    list_doctors,
    reschedule_appointment,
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
