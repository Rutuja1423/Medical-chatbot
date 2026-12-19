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
    book_appointment as db_book_appointment,
    cancel_appointment as db_cancel_appointment,
    get_booking as db_get_booking,
    list_doctors as db_list_doctors,
    reschedule_appointment as db_reschedule_appointment,
)
from logger_config import get_logger
from validation import ValidationError

logger = get_logger("tools")


class ListDoctorsInput(BaseModel):
    specialty: str = Field(
        default="",
        description=(
            "Optional medical specialization or doctor name to filter by "
            "(e.g., 'Cardiology', 'Dermatology', 'General', 'Dr. Sharma'). "
            "Leave empty to list all active doctors."
        ),
    )


class GetAvailableSlotsInput(BaseModel):
    doctor_or_specialty: str = Field(
        default="",
        description=(
            "Doctor name (e.g., 'Dr. Sharma') or specialization (e.g., 'Cardiology') "
            "to inspect live available appointment slots. Leave empty for all doctors."
        ),
    )


class BookAppointmentInput(BaseModel):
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
        description="Exact doctor name retrieved from list_doctors or get_available_slots.",
    )
    slot_time: str = Field(
        ...,
        description="Exact available ISO 8601 appointment slot (e.g., '2026-12-20T10:00:00').",
    )


class CancelAppointmentInput(BaseModel):
    booking_id: str = Field(
        ...,
        description="Booking ID to cancel (e.g., 'MED-A1B2C3D4').",
    )
    verification_phone: str = Field(
        default="",
        description="Registered phone number used when booking, required to verify ownership.",
    )


class CheckAppointmentStatusInput(BaseModel):
    booking_id: str = Field(
        ...,
        description="Booking ID to look up (e.g., 'MED-A1B2C3D4').",
    )
    verification_phone: str = Field(
        default="",
        description="Registered phone number used when booking, required for patient privacy.",
    )


class RescheduleAppointmentInput(BaseModel):
    booking_id: str = Field(
        ...,
        description="Existing confirmed booking ID (e.g., 'MED-A1B2C3D4').",
    )
    new_slot_time: str = Field(
        ...,
        description="New available ISO 8601 slot retrieved from get_available_slots.",
    )
    verification_phone: str = Field(
        default="",
        description="Registered phone number used when booking, required to verify ownership.",
    )


def _json_response(payload: dict) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False)


def create_tools(db_path: Optional[str] = None) -> list[StructuredTool]:
    """Build the six LangChain database tools bound to an optional SQLite path."""

    def _list_doctors(specialty: str = "") -> str:
        try:
            doctors = db_list_doctors(
                specialty=specialty, db_path=db_path, active_only=True
            )
            if not doctors:
                return _json_response(
                    {
                        "success": True,
                        "count": 0,
                        "doctors": [],
                        "message": (
                            f"No active doctors found matching '{specialty}'. "
                            "Call list_doctors with an empty string to see all active doctors."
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
                            "designation": doc["designation"],
                            "experience_years": doc["experience_years"],
                            "description": doc["description"],
                            "open_slot_count": len(doc["available_slots"]),
                        }
                        for doc in doctors
                    ],
                }
            )
        except DatabaseError as exc:
            logger.error("list_doctors failed: %s", exc)
            return _json_response(
                {"success": False, "error": "Unable to retrieve the doctor directory right now."}
            )
        except Exception as exc:
            logger.exception("Unexpected error in list_doctors: %s", exc)
            return _json_response(
                {"success": False, "error": "An unexpected error occurred while listing doctors."}
            )

    def _get_available_slots(doctor_or_specialty: str = "") -> str:
        try:
            doctors = db_list_doctors(
                specialty=doctor_or_specialty,
                db_path=db_path,
                active_only=True,
            )
            if not doctors:
                return _json_response(
                    {
                        "success": True,
                        "doctors": [],
                        "message": (
                            f"No active doctors found matching '{doctor_or_specialty}'."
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
                            "designation": doc["designation"],
                            "available_slots": doc["formatted_slots"],
                        }
                        for doc in doctors
                    ],
                }
            )
        except DatabaseError as exc:
            logger.error("get_available_slots failed: %s", exc)
            return _json_response(
                {"success": False, "error": "Unable to retrieve live slot availability right now."}
            )
        except Exception as exc:
            logger.exception("Unexpected error in get_available_slots: %s", exc)
            return _json_response(
                {"success": False, "error": "An unexpected error occurred while checking slots."}
            )

    def _book_appointment(
        patient_name: str,
        phone: str,
        doctor_name: str,
        slot_time: str,
    ) -> str:
        try:
            booking = db_book_appointment(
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
            logger.exception("Unexpected error in book_appointment: %s", exc)
            return _json_response(
                {
                    "success": False,
                    "error": "An unexpected error occurred while booking the appointment.",
                }
            )

    def _cancel_appointment(booking_id: str, verification_phone: str = "") -> str:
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
            result = db_cancel_appointment(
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
            logger.exception("Unexpected error in cancel_appointment: %s", exc)
            return _json_response(
                {
                    "success": False,
                    "error": "An unexpected error occurred while cancelling the appointment.",
                }
            )

    def _check_appointment_status(booking_id: str, verification_phone: str = "") -> str:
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
            booking = db_get_booking(
                booking_id=booking_id,
                db_path=db_path,
                verification_phone=verification_phone,
            )
            return _json_response({"success": True, "booking": booking})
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
            logger.exception("Unexpected error in check_appointment_status: %s", exc)
            return _json_response(
                {
                    "success": False,
                    "error": "An unexpected error occurred while checking appointment status.",
                }
            )

    def _reschedule_appointment(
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
            result = db_reschedule_appointment(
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
            logger.exception("Unexpected error in reschedule_appointment: %s", exc)
            return _json_response(
                {
                    "success": False,
                    "error": "An unexpected error occurred while rescheduling the appointment.",
                }
            )

    return [
        StructuredTool.from_function(
            func=_list_doctors,
            name="list_doctors",
            description=(
                "Search active hospital doctors by specialization or doctor name "
                "(or pass an empty string to list all active doctors with experience and descriptions)."
            ),
            args_schema=ListDoctorsInput,
        ),
        StructuredTool.from_function(
            func=_get_available_slots,
            name="get_available_slots",
            description=(
                "Retrieve live available future appointment slots directly from SQLite "
                "for a doctor name, specialization, or all active doctors."
            ),
            args_schema=GetAvailableSlotsInput,
        ),
        StructuredTool.from_function(
            func=_book_appointment,
            name="book_appointment",
            description=(
                "Book an available appointment slot in SQLite after collecting and explicitly confirming "
                "patient name, valid Indian phone number, exact doctor name, and exact ISO 8601 slot time."
            ),
            args_schema=BookAppointmentInput,
        ),
        StructuredTool.from_function(
            func=_cancel_appointment,
            name="cancel_appointment",
            description=(
                "Cancel an existing confirmed appointment by booking ID and registered phone number, "
                "and restore the original slot to availability."
            ),
            args_schema=CancelAppointmentInput,
        ),
        StructuredTool.from_function(
            func=_check_appointment_status,
            name="check_appointment_status",
            description=(
                "Check appointment status and details (patient name, doctor, slot time, status) "
                "after verifying the registered phone number."
            ),
            args_schema=CheckAppointmentStatusInput,
        ),
        StructuredTool.from_function(
            func=_reschedule_appointment,
            name="reschedule_appointment",
            description=(
                "Atomically reschedule an existing confirmed appointment to a new available slot "
                "after verifying the registered phone number."
            ),
            args_schema=RescheduleAppointmentInput,
        ),
    ]


# Default module-level tool instances bound to the configured database path.
ALL_TOOLS: list[StructuredTool] = create_tools()
list_doctors = ALL_TOOLS[0]
get_available_slots = ALL_TOOLS[1]
book_appointment = ALL_TOOLS[2]
cancel_appointment = ALL_TOOLS[3]
check_appointment_status = ALL_TOOLS[4]
reschedule_appointment = ALL_TOOLS[5]

# Backward-compatible aliases for existing callers.
list_doctors_and_slots = get_available_slots
book_slot = book_appointment
cancel_booking = cancel_appointment
get_booking_status = check_appointment_status
reschedule_booking = reschedule_appointment
