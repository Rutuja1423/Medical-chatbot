"""LangChain tool definitions backed directly by SQLite database operations."""

from __future__ import annotations

import json
from typing import Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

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
    list_doctors,
    reschedule_appointment,
)
from logger_config import get_logger
from validation import ValidationError

logger = get_logger("tools")


class ListDoctorsInput(BaseModel):
    specialty: str = Field(
        default="",
        description=(
            "Medical specialty to search (e.g., 'Cardiology', 'Dermatology', 'General'). "
            "Leave empty or pass 'all' to list every doctor and available slot."
        ),
    )


class BookSlotInput(BaseModel):
    patient_name: str = Field(
        ...,
        description="Full name of the patient.",
    )
    phone: str = Field(
        ...,
        description="Patient's 10-digit Indian mobile number (optional +91 prefix).",
    )
    doctor_name: str = Field(
        ...,
        description="Exact doctor name retrieved from list_doctors_and_slots (e.g., 'Dr. Sharma').",
    )
    slot_time: str = Field(
        ...,
        description="Exact available appointment slot in ISO 8601 format (e.g., '2026-12-20T10:00:00').",
    )


class CancelBookingInput(BaseModel):
    booking_id: str = Field(
        ...,
        description="Booking ID to cancel (e.g., 'MED-A1B2C3D4').",
    )
    verification_phone: str = Field(
        default="",
        description=(
            "Registered phone number used when booking, to verify ownership before cancelling."
        ),
    )


class GetBookingStatusInput(BaseModel):
    booking_id: str = Field(
        ...,
        description="Booking ID to look up (e.g., 'MED-A1B2C3D4').",
    )
    verification_phone: str = Field(
        default="",
        description=(
            "Registered phone number used when booking. Required to protect patient privacy before returning details."
        ),
    )


class RescheduleBookingInput(BaseModel):
    booking_id: str = Field(
        ...,
        description="Existing confirmed booking ID (e.g., 'MED-A1B2C3D4').",
    )
    new_slot_time: str = Field(
        ...,
        description="New available appointment slot in ISO 8601 format retrieved from list_doctors_and_slots.",
    )
    verification_phone: str = Field(
        default="",
        description=(
            "Registered phone number used when booking, to verify ownership before rescheduling."
        ),
    )


def _json_response(payload: dict) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False)


def create_tools(db_path: Optional[str] = None) -> list[StructuredTool]:
    """Build the five LangChain database tools bound to an optional SQLite path."""

    def _list_doctors_and_slots(specialty: str = "") -> str:
        try:
            doctors = list_doctors(specialty=specialty, db_path=db_path)
            if not doctors:
                return _json_response(
                    {
                        "success": True,
                        "doctors": [],
                        "message": (
                            f"No doctors found matching '{specialty}'. "
                            "Call list_doctors_and_slots with an empty specialty to see all available doctors."
                        ),
                    }
                )

            return _json_response(
                {
                    "success": True,
                    "count": len(doctors),
                    "doctors": [
                        {
                            "name": doc["name"],
                            "specialty": doc["specialty"],
                            "available_slots": doc["formatted_slots"],
                        }
                        for doc in doctors
                    ],
                }
            )
        except DatabaseError as exc:
            logger.error("list_doctors_and_slots failed: %s", exc)
            return _json_response(
                {"success": False, "error": "Unable to retrieve doctor availability right now."}
            )
        except Exception as exc:
            logger.exception("Unexpected error in list_doctors_and_slots: %s", exc)
            return _json_response(
                {"success": False, "error": "An unexpected error occurred while checking availability."}
            )

    def _book_slot(
        patient_name: str,
        phone: str,
        doctor_name: str,
        slot_time: str,
    ) -> str:
        try:
            booking = book_appointment(
                patient_name=patient_name,
                phone=phone,
                doctor_name=doctor_name,
                slot_time=slot_time,
                db_path=db_path,
            )
            return _json_response(
                {
                    "success": True,
                    "message": "Appointment confirmed successfully.",
                    "booking": booking,
                }
            )
        except (
            ValidationError,
            DoctorNotFoundError,
            SlotUnavailableError,
            DuplicateBookingError,
        ) as exc:
            return _json_response({"success": False, "error": str(exc)})
        except DatabaseError:
            return _json_response(
                {
                    "success": False,
                    "error": "Unable to complete booking due to a database error. Please try again shortly.",
                }
            )
        except Exception as exc:
            logger.exception("Unexpected error in book_slot: %s", exc)
            return _json_response(
                {
                    "success": False,
                    "error": "An unexpected error occurred while booking the appointment.",
                }
            )

    def _cancel_booking(booking_id: str, verification_phone: str = "") -> str:
        if not verification_phone or not verification_phone.strip():
            return _json_response(
                {
                    "success": False,
                    "verification_required": True,
                    "error": (
                        "For patient privacy and security, please provide the registered phone number "
                        "associated with this booking before cancelling."
                    ),
                }
            )
        try:
            result = cancel_appointment(
                booking_id=booking_id,
                db_path=db_path,
                verification_phone=verification_phone,
            )
            return _json_response(
                {
                    "success": True,
                    "message": "Appointment cancelled and slot restored successfully.",
                    "booking": result,
                }
            )
        except (
            ValidationError,
            BookingNotFoundError,
            AuthorizationError,
            BookingAlreadyCancelledError,
        ) as exc:
            return _json_response({"success": False, "error": str(exc)})
        except DatabaseError:
            return _json_response(
                {
                    "success": False,
                    "error": "Unable to cancel the appointment due to a database error. Please try again.",
                }
            )
        except Exception as exc:
            logger.exception("Unexpected error in cancel_booking: %s", exc)
            return _json_response(
                {
                    "success": False,
                    "error": "An unexpected error occurred while cancelling the appointment.",
                }
            )

    def _get_booking_status(booking_id: str, verification_phone: str = "") -> str:
        if not verification_phone or not verification_phone.strip():
            return _json_response(
                {
                    "success": False,
                    "verification_required": True,
                    "error": (
                        "For patient privacy, please provide the registered phone number "
                        "used during booking to view appointment details."
                    ),
                }
            )
        try:
            booking = get_booking(
                booking_id=booking_id,
                db_path=db_path,
                verification_phone=verification_phone,
            )
            return _json_response(
                {
                    "success": True,
                    "booking": booking,
                }
            )
        except (ValidationError, BookingNotFoundError, AuthorizationError) as exc:
            return _json_response({"success": False, "error": str(exc)})
        except DatabaseError:
            return _json_response(
                {
                    "success": False,
                    "error": "Unable to fetch booking details right now. Please try again.",
                }
            )
        except Exception as exc:
            logger.exception("Unexpected error in get_booking_status: %s", exc)
            return _json_response(
                {
                    "success": False,
                    "error": "An unexpected error occurred while checking booking status.",
                }
            )

    def _reschedule_booking(
        booking_id: str,
        new_slot_time: str,
        verification_phone: str = "",
    ) -> str:
        if not verification_phone or not verification_phone.strip():
            return _json_response(
                {
                    "success": False,
                    "verification_required": True,
                    "error": (
                        "For patient privacy and security, please provide the registered phone number "
                        "associated with this booking before rescheduling."
                    ),
                }
            )
        try:
            result = reschedule_appointment(
                booking_id=booking_id,
                new_slot_time=new_slot_time,
                db_path=db_path,
                verification_phone=verification_phone,
            )
            return _json_response(
                {
                    "success": True,
                    "message": "Appointment rescheduled successfully.",
                    "booking": result,
                }
            )
        except (
            ValidationError,
            BookingNotFoundError,
            AuthorizationError,
            BookingAlreadyCancelledError,
            DuplicateBookingError,
            DoctorNotFoundError,
            SlotUnavailableError,
        ) as exc:
            return _json_response({"success": False, "error": str(exc)})
        except DatabaseError:
            return _json_response(
                {
                    "success": False,
                    "error": "Unable to reschedule the appointment due to a database error. Please try again.",
                }
            )
        except Exception as exc:
            logger.exception("Unexpected error in reschedule_booking: %s", exc)
            return _json_response(
                {
                    "success": False,
                    "error": "An unexpected error occurred while rescheduling the appointment.",
                }
            )

    return [
        StructuredTool.from_function(
            func=_list_doctors_and_slots,
            name="list_doctors_and_slots",
            description=(
                "Search doctors by medical specialty (or pass an empty string to see all doctors) "
                "and retrieve their live available appointment slots directly from SQLite."
            ),
            args_schema=ListDoctorsInput,
        ),
        StructuredTool.from_function(
            func=_book_slot,
            name="book_slot",
            description=(
                "Book an available appointment slot in SQLite after collecting and confirming "
                "patient name, valid Indian phone number, exact doctor name, and exact ISO 8601 slot time."
            ),
            args_schema=BookSlotInput,
        ),
        StructuredTool.from_function(
            func=_cancel_booking,
            name="cancel_booking",
            description=(
                "Cancel an existing confirmed appointment by booking ID and registered phone number, "
                "and restore the original slot to availability."
            ),
            args_schema=CancelBookingInput,
        ),
        StructuredTool.from_function(
            func=_get_booking_status,
            name="get_booking_status",
            description=(
                "Retrieve appointment details (patient name, doctor name, slot time, status) "
                "for a booking ID after verifying the patient's registered phone number."
            ),
            args_schema=GetBookingStatusInput,
        ),
        StructuredTool.from_function(
            func=_reschedule_booking,
            name="reschedule_booking",
            description=(
                "Atomically reschedule an existing confirmed appointment to a new available slot "
                "after verifying the registered phone number."
            ),
            args_schema=RescheduleBookingInput,
        ),
    ]


# Default module-level tool instances bound to the configured database path.
ALL_TOOLS: list[StructuredTool] = create_tools()
list_doctors_and_slots = ALL_TOOLS[0]
book_slot = ALL_TOOLS[1]
cancel_booking = ALL_TOOLS[2]
get_booking_status = ALL_TOOLS[3]
reschedule_booking = ALL_TOOLS[4]
