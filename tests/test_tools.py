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


def test_tool_suite_end_to_end(tool_map: dict) -> None:
    # 1. List cardiologists.
    list_res = json.loads(tool_map["list_doctors_and_slots"].invoke({"specialty": "Cardiology"}))
    assert list_res["success"] is True
    assert list_res["count"] == 2
    doctor = list_res["doctors"][0]
    slot_1 = doctor["available_slots"][0]["iso"]
    slot_2 = doctor["available_slots"][1]["iso"]

    # 2. Book appointment.
    book_res = json.loads(
        tool_map["book_slot"].invoke(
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

    # 3. Get booking status WITHOUT phone verification -> privacy block.
    unauth_res = json.loads(
        tool_map["get_booking_status"].invoke({"booking_id": booking_id})
    )
    assert unauth_res["success"] is False
    assert unauth_res["verification_required"] is True
    assert "Siddharth" not in json.dumps(unauth_res)

    # 4. Get booking status WITH wrong phone -> denied.
    wrong_phone_res = json.loads(
        tool_map["get_booking_status"].invoke(
            {"booking_id": booking_id, "verification_phone": "9876522222"}
        )
    )
    assert wrong_phone_res["success"] is False
    assert "Siddharth" not in json.dumps(wrong_phone_res)

    # 5. Get booking status WITH matching phone -> full safe details.
    status_res = json.loads(
        tool_map["get_booking_status"].invoke(
            {"booking_id": booking_id, "verification_phone": "9876511111"}
        )
    )
    assert status_res["success"] is True
    assert status_res["booking"]["patient_name"] == "Siddharth Patel"
    assert status_res["booking"]["status"] == "Confirmed"

    # 6. Reschedule appointment.
    resched_res = json.loads(
        tool_map["reschedule_booking"].invoke(
            {
                "booking_id": booking_id,
                "new_slot_time": slot_2,
                "verification_phone": "9876511111",
            }
        )
    )
    assert resched_res["success"] is True
    assert resched_res["booking"]["slot_time"] == slot_2

    # 7. Cancel appointment.
    cancel_res = json.loads(
        tool_map["cancel_booking"].invoke(
            {"booking_id": booking_id, "verification_phone": "9876511111"}
        )
    )
    assert cancel_res["success"] is True
    assert cancel_res["booking"]["status"] == "Cancelled"


def test_tool_rejects_invalid_phone_and_unknown_booking(tool_map: dict) -> None:
    doctors = json.loads(tool_map["list_doctors_and_slots"].invoke({"specialty": ""}))
    doc = doctors["doctors"][0]
    slot = doc["available_slots"][0]["iso"]

    bad_phone = json.loads(
        tool_map["book_slot"].invoke(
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
        tool_map["get_booking_status"].invoke(
            {"booking_id": "MED-00000000", "verification_phone": "9876543210"}
        )
    )
    assert missing["success"] is False
