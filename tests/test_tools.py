"""Tests for LangChain StructuredTool wrappers bound to a temporary SQLite DB."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from database import init_db
from tools import create_tools


@pytest.fixture()
def tool_map(tmp_path: Path) -> dict:
    db_file = str(tmp_path / "tools_test.db")
    init_db(db_file)
    tools = create_tools(db_path=db_file)
    return {t.name: t for t in tools}


def test_expected_six_tools_registered(tool_map: dict) -> None:
    assert set(tool_map.keys()) == {
        "list_doctors",
        "get_available_slots",
        "book_appointment",
        "cancel_appointment",
        "check_appointment_status",
        "reschedule_appointment",
    }


def test_tool_suite_end_to_end(tool_map: dict) -> None:
    # 1. List cardiologists via list_doctors.
    docs_res = json.loads(tool_map["list_doctors"].invoke({"specialty": "Cardiology"}))
    assert docs_res["success"] is True
    assert docs_res["count"] == 2
    assert docs_res["doctors"][0]["experience_years"] > 0

    # 2. Retrieve live slots via get_available_slots.
    slots_res = json.loads(
        tool_map["get_available_slots"].invoke({"doctor_or_specialty": "Cardiology"})
    )
    assert slots_res["success"] is True
    doctor = slots_res["doctors"][0]
    slot_1 = doctor["available_slots"][0]["iso"]
    slot_2 = doctor["available_slots"][1]["iso"]

    # 3. Book appointment.
    book_res = json.loads(
        tool_map["book_appointment"].invoke(
            {
                "patient_name": "Siddharth Patel",
                "phone": "+91 98765 11111",
                "doctor_name": doctor["name"],
                "slot_time": slot_1,
            }
        )
    )
    assert book_res["success"] is True
    booking_id = book_res["booking"]["booking_id"]

    # 4. Check status WITHOUT phone verification -> privacy block.
    unauth_res = json.loads(
        tool_map["check_appointment_status"].invoke({"booking_id": booking_id})
    )
    assert unauth_res["success"] is False
    assert unauth_res["verification_required"] is True
    assert "Siddharth" not in json.dumps(unauth_res)

    # 5. Check status WITH wrong phone -> denied.
    wrong_phone_res = json.loads(
        tool_map["check_appointment_status"].invoke(
            {"booking_id": booking_id, "verification_phone": "9876522222"}
        )
    )
    assert wrong_phone_res["success"] is False
    assert "Siddharth" not in json.dumps(wrong_phone_res)

    # 6. Check status WITH matching phone -> full safe details.
    status_res = json.loads(
        tool_map["check_appointment_status"].invoke(
            {"booking_id": booking_id, "verification_phone": "9876511111"}
        )
    )
    assert status_res["success"] is True
    assert status_res["booking"]["patient_name"] == "Siddharth Patel"
    assert status_res["booking"]["status"] == "Confirmed"

    # 7. Reschedule appointment.
    resched_res = json.loads(
        tool_map["reschedule_appointment"].invoke(
            {
                "booking_id": booking_id,
                "new_slot_time": slot_2,
                "verification_phone": "9876511111",
            }
        )
    )
    assert resched_res["success"] is True
    assert resched_res["booking"]["slot_time"] == slot_2

    # 8. Cancel appointment.
    cancel_res = json.loads(
        tool_map["cancel_appointment"].invoke(
            {"booking_id": booking_id, "verification_phone": "9876511111"}
        )
    )
    assert cancel_res["success"] is True
    assert cancel_res["booking"]["status"] == "Cancelled"


def test_tool_rejects_invalid_phone_and_unknown_booking(tool_map: dict) -> None:
    slots = json.loads(
        tool_map["get_available_slots"].invoke({"doctor_or_specialty": ""})
    )
    doc = slots["doctors"][0]
    slot = doc["available_slots"][0]["iso"]

    bad_phone = json.loads(
        tool_map["book_appointment"].invoke(
            {
                "patient_name": "Neha Singh",
                "phone": "1234567890",
                "doctor_name": doc["name"],
                "slot_time": slot,
            }
        )
    )
    assert bad_phone["success"] is False

    missing = json.loads(
        tool_map["check_appointment_status"].invoke(
            {"booking_id": "MED-00000000", "verification_phone": "9876543210"}
        )
    )
    assert missing["success"] is False
