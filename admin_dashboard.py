"""Staff Portal Login & Hospital Operations Dashboard for MediBook AI.

Enforces authentication before loading or displaying any appointment data,
masks patient phone numbers, and shares the exact same SQLite database as
the patient-facing reception desk.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from html import escape
from typing import Optional

import pandas as pd
import streamlit as st

from config import Settings
from database import (
    BookingAlreadyCancelledError,
    BookingNotFoundError,
    DatabaseError,
    DoctorNotFoundError,
    SlotUnavailableError,
    add_doctor,
    add_doctor_slot,
    block_doctor_slot,
    cancel_appointment,
    get_booked_slots_for_doctor,
    get_specialties,
    list_appointments,
    list_audit_logs,
    list_doctors,
    reschedule_appointment,
    set_doctor_active,
    unblock_doctor_slot,
    update_doctor,
    update_doctor_slot,
)
from validation import ValidationError, format_slot_display


def _combine_date_time_iso(date_val, time_val) -> str:
    return datetime.combine(date_val, time_val).replace(second=0, microsecond=0).isoformat(
        timespec="seconds"
    )


def _render_staff_login(settings: Settings, on_back_to_patient) -> None:
    """Render the split-panel Staff Portal login card."""
    # Compact top bar for the login screen.
    nav_left, nav_right = st.columns([4, 1.3], vertical_alignment="center")
    with nav_left:
        st.markdown(
            """
            <div class="mb-brand">
                <div class="mb-logo">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 5v14M5 12h14"/>
                    </svg>
                </div>
                <div>
                    <div class="mb-brand-title">MediBook AI</div>
                    <div class="mb-brand-sub">Hospital staff portal</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with nav_right:
        if st.button("← Back to reception", key="login_back_btn", use_container_width=True):
            on_back_to_patient()

    st.markdown('<div style="height: 2.2rem;"></div>', unsafe_allow_html=True)

    _, left_col, right_col, _ = st.columns([0.12, 1, 1, 0.12], gap="small")

    with left_col:
        st.markdown(
            """
            <div class="mb-login-left">
                <div>
                    <span class="mb-login-badge">
                        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#5EEAD4" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                            <rect x="3" y="11" width="18" height="11" rx="2" ry="2"/>
                            <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
                        </svg>
                        Protected staff area
                    </span>
                    <h2 class="mb-login-heading">Operational clarity for the front desk.</h2>
                    <p class="mb-login-desc">
                        Review appointment volume, slot capacity, and the latest audit events without exposing patient phone numbers.
                    </p>
                </div>
                <div class="mb-login-features">
                    <div class="mb-login-feature-row">
                        <div class="mb-feature-icon">
                            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#2DD4BF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>
                            </svg>
                        </div>
                        <div>
                            <div class="mb-feature-title">Live health and availability view</div>
                            <div class="mb-feature-sub">Real-time doctor rosters, open slots, and booking volume synced to SQLite.</div>
                        </div>
                    </div>
                    <div class="mb-login-feature-row">
                        <div class="mb-feature-icon">
                            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#2DD4BF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                                <path d="m9 12 2 2 4-4"/>
                            </svg>
                        </div>
                        <div>
                            <div class="mb-feature-title">Privacy-safe appointment history</div>
                            <div class="mb-feature-sub">Masked patient records and full operational audit trail without raw phone numbers.</div>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="mb-login-right-head">
                    <div class="mb-eyebrow">DEMO ACCESS</div>
                    <h2 class="mb-login-right-title">Open staff portal</h2>
                    <p class="mb-login-right-desc">
                        Sign in with your configured staff passcode. In production, enforce SSO, MFA, and role-based access control backed by a managed database.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if not settings.is_admin_enabled():
                st.warning(
                    "Staff passcode is not configured yet. Set `STAFF_PASSCODE` "
                    "(or `STAFF_PASSCODE_HASH`) in your `.env` file or Streamlit Secrets "
                    "to unlock the staff portal."
                )

            with st.form("staff_portal_login_form", clear_on_submit=True):
                st.markdown(
                    '<label style="font-size:0.86rem; font-weight:600; color:#0F1E36;">Staff passcode</label>',
                    unsafe_allow_html=True,
                )
                passcode = st.text_input(
                    "Staff passcode",
                    type="password",
                    placeholder="Enter staff passcode",
                    label_visibility="collapsed",
                    disabled=not settings.is_admin_enabled(),
                )
                submitted = st.form_submit_button(
                    "🔒 Continue securely",
                    type="primary",
                    use_container_width=True,
                    disabled=not settings.is_admin_enabled(),
                )
                if submitted:
                    if settings.verify_staff_passcode(passcode):
                        st.session_state["admin_authenticated"] = True
                        st.session_state["admin_role"] = "staff"
                        st.session_state["selected_appt_id"] = None
                        st.rerun()
                    else:
                        st.error("Invalid staff passcode. Please try again.")

            st.caption(
                "No patient records or schedule management tools are loaded until authentication succeeds."
            )


def _render_kpi_card(label: str, value: int, tone: str = "teal") -> str:
    accent_map = {
        "teal": "#0D9488",
        "navy": "#0F1E36",
        "emerald": "#059669",
        "rose": "#E11D48",
        "slate": "#475569",
        "sky": "#0284C7",
    }
    color = accent_map.get(tone, "#0D9488")
    return f"""
    <div class="mb-kpi-card" style="border-top: 3px solid {color};">
        <div class="mb-kpi-label">{escape(label)}</div>
        <div class="mb-kpi-value" style="color:{color};">{value}</div>
    </div>
    """


def _render_appointments_tab(
    filtered_appts: list[dict],
    all_doctors: list[dict],
    db_path: Optional[str],
) -> None:
    search_query = st.text_input(
        "Search appointments",
        placeholder="Search by Appointment ID, patient name, doctor, or specialization...",
        key="staff_appt_search",
    ).strip().lower()

    rows = filtered_appts
    if search_query:
        rows = [
            a
            for a in filtered_appts
            if search_query in a["booking_id"].lower()
            or search_query in a["patient_name"].lower()
            or search_query in a["doctor_name"].lower()
            or search_query in a["specialty"].lower()
        ]

    if not rows:
        st.info("No appointments match the current filters.")
        return

    table_df = pd.DataFrame(
        [
            {
                "Appointment ID": a["booking_id"],
                "Patient Name": a["patient_name"],
                "Doctor Name": a["doctor_name"],
                "Specialization": a["specialty"],
                "Appointment Date": a["appointment_date"],
                "Appointment Time": a["appointment_time"],
                "Booking Status": a["status"],
            }
            for a in rows
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)
    st.caption("Patient phone numbers are never displayed in the staff dashboard.")

    st.markdown("#### Manage Selected Appointment")
    appt_map = {a["booking_id"]: a for a in rows}
    selected_id = st.selectbox(
        "Select appointment ID",
        options=list(appt_map.keys()),
        format_func=lambda bid: (
            f"{bid} — {appt_map[bid]['doctor_name']} · {appt_map[bid]['slot_display']} ({appt_map[bid]['status']})"
        ),
        key="staff_manage_appt_id",
    )
    appt = appt_map[selected_id]

    detail_col, action_col = st.columns([1.2, 1.3], gap="large")
    with detail_col:
        status_cls = "mb-status-ok" if appt["status"] == "Confirmed" else "mb-status-cancel"
        st.markdown(
            f"""
            <div class="mb-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.5rem;">
                    <strong style="color:#0F1E36; font-size:1rem;">{escape(appt['booking_id'])}</strong>
                    <span class="{status_cls}">{escape(appt['status'])}</span>
                </div>
                <div style="font-size:0.88rem; color:#334155; line-height:1.65;">
                    <div><strong>Patient:</strong> {escape(appt['patient_name'])}</div>
                    <div><strong>Doctor:</strong> {escape(appt['doctor_name'])} ({escape(appt['specialty'])})</div>
                    <div><strong>Date:</strong> {escape(appt['appointment_date'])}</div>
                    <div><strong>Time:</strong> {escape(appt['appointment_time'])}</div>
                    <div><strong>Created:</strong> {escape(appt['created_at'])}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with action_col:
        if appt["status"] == "Cancelled":
            st.info("This appointment is already cancelled. No further modifications allowed.")
            return

        # Cancel action
        if st.button(
            "Cancel appointment",
            key=f"staff_cancel_{selected_id}",
            type="secondary",
            use_container_width=True,
        ):
            try:
                cancel_appointment(booking_id=selected_id, db_path=db_path)
                st.success(f"Cancelled {selected_id} and restored the slot.")
                st.rerun()
            except (
                ValidationError,
                BookingNotFoundError,
                BookingAlreadyCancelledError,
                DatabaseError,
            ) as exc:
                st.error(str(exc))

        # Reschedule action using doctor's live open slots
        doctor_obj = next(
            (d for d in all_doctors if d["name"].lower() == appt["doctor_name"].lower()),
            None,
        )
        open_slots = doctor_obj["formatted_slots"] if doctor_obj else []
        if open_slots:
            with st.form(f"staff_resched_form_{selected_id}"):
                chosen_slot = st.selectbox(
                    "Reschedule to available slot",
                    options=[s["iso"] for s in open_slots],
                    format_func=lambda iso: format_slot_display(iso),
                )
                if st.form_submit_button("Confirm reschedule", type="primary", use_container_width=True):
                    try:
                        reschedule_appointment(
                            booking_id=selected_id,
                            new_slot_time=chosen_slot,
                            db_path=db_path,
                        )
                        st.success(
                            f"Rescheduled {selected_id} to {format_slot_display(chosen_slot)}."
                        )
                        st.rerun()
                    except (
                        ValidationError,
                        BookingNotFoundError,
                        BookingAlreadyCancelledError,
                        SlotUnavailableError,
                        DatabaseError,
                    ) as exc:
                        st.error(str(exc))
        else:
            st.caption("No other open slots available for this doctor. Add a slot under the Slots tab to reschedule.")


def _render_doctors_tab(all_doctors: list[dict], db_path: Optional[str]) -> None:
    add_col, list_col = st.columns([1, 1.6], gap="large")

    with add_col:
        st.markdown("#### Add New Doctor")
        with st.form("staff_add_doctor_form", clear_on_submit=True):
            doc_name = st.text_input("Full name", placeholder="e.g., Dr. Kavita Menon")
            doc_spec = st.text_input("Specialization", placeholder="e.g., Neurology")
            doc_desig = st.text_input("Designation", placeholder="e.g., Consultant Neurologist")
            doc_exp = st.number_input("Years of experience", min_value=0, max_value=70, value=8)
            doc_desc = st.text_area(
                "Short description",
                placeholder="Brief summary of clinical focus and consultation scope.",
                height=80,
            )
            add_slot_date = st.date_input(
                "Optional first available date",
                value=datetime.now().date() + timedelta(days=1),
            )
            add_slot_time = st.time_input(
                "Optional first slot time",
                value=datetime.strptime("10:00", "%H:%M").time(),
            )
            include_first = st.checkbox("Add this initial slot", value=True)
            if st.form_submit_button("Add doctor", type="primary", use_container_width=True):
                try:
                    initial = (
                        [_combine_date_time_iso(add_slot_date, add_slot_time)]
                        if include_first
                        else []
                    )
                    created = add_doctor(
                        name=doc_name,
                        specialty=doc_spec,
                        designation=doc_desig,
                        experience_years=int(doc_exp),
                        description=doc_desc,
                        initial_slots=initial,
                        db_path=db_path,
                    )
                    st.success(f"Added {created['name']} to the directory.")
                    st.rerun()
                except (ValidationError, DatabaseError) as exc:
                    st.error(str(exc))

    with list_col:
        st.markdown("#### Manage Existing Doctors")
        if not all_doctors:
            st.info("No doctors in database.")
            return

        for doc in all_doctors:
            badge = "Active" if doc["is_active"] else "Inactive"
            with st.expander(f"{doc['name']} — {doc['specialty']} ({badge})"):
                with st.form(f"edit_doc_{doc['id']}"):
                    e_name = st.text_input("Name", value=doc["name"], key=f"en_{doc['id']}")
                    e_spec = st.text_input("Specialization", value=doc["specialty"], key=f"es_{doc['id']}")
                    e_desig = st.text_input("Designation", value=doc["designation"], key=f"ed_{doc['id']}")
                    e_exp = st.number_input(
                        "Experience (years)",
                        min_value=0,
                        max_value=70,
                        value=max(0, int(doc["experience_years"])),
                        key=f"ex_{doc['id']}",
                    )
                    e_desc = st.text_area(
                        "Description",
                        value=doc["description"],
                        key=f"edesc_{doc['id']}",
                        height=70,
                    )
                    if st.form_submit_button("Save changes", type="primary"):
                        try:
                            update_doctor(
                                doctor_id=doc["id"],
                                name=e_name,
                                specialty=e_spec,
                                designation=e_desig,
                                experience_years=int(e_exp),
                                description=e_desc,
                                db_path=db_path,
                            )
                            st.success(f"Updated {e_name}.")
                            st.rerun()
                        except (ValidationError, DoctorNotFoundError, DatabaseError) as exc:
                            st.error(str(exc))

                toggle_label = "Deactivate doctor" if doc["is_active"] else "Activate doctor"
                if st.button(toggle_label, key=f"toggle_doc_{doc['id']}"):
                    try:
                        set_doctor_active(doc["id"], not doc["is_active"], db_path=db_path)
                        st.success(
                            f"{doc['name']} is now {'inactive' if doc['is_active'] else 'active'}."
                        )
                        st.rerun()
                    except (DoctorNotFoundError, DatabaseError) as exc:
                        st.error(str(exc))


def _render_slots_tab(all_doctors: list[dict], db_path: Optional[str]) -> None:
    if not all_doctors:
        st.info("Add a doctor before managing slots.")
        return

    doc_map = {doc["name"]: doc for doc in all_doctors}
    selected_name = st.selectbox(
        "Choose doctor",
        options=list(doc_map.keys()),
        key="staff_slot_doc_select",
    )
    doc = doc_map[selected_name]
    booked_slots = get_booked_slots_for_doctor(doc["name"], db_path=db_path)

    cap1, cap2, cap3 = st.columns(3)
    cap1.metric("Available Open Slots", len(doc["available_slots"]))
    cap2.metric("Booked (Confirmed)", len(booked_slots))
    cap3.metric("Blocked Slots", len(doc["blocked_slots"]))

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.markdown("##### Add New Slot")
        with st.form(f"add_slot_form_{doc['id']}"):
            s_date = st.date_input(
                "Date",
                value=datetime.now().date() + timedelta(days=2),
                key=f"sd_{doc['id']}",
            )
            s_time = st.time_input(
                "Time",
                value=datetime.strptime("11:00", "%H:%M").time(),
                key=f"st_{doc['id']}",
            )
            if st.form_submit_button("Add slot", type="primary", use_container_width=True):
                try:
                    iso = _combine_date_time_iso(s_date, s_time)
                    add_doctor_slot(doc["id"], iso, db_path=db_path)
                    st.success(f"Added {format_slot_display(iso)} for {doc['name']}.")
                    st.rerun()
                except (ValidationError, SlotUnavailableError, DoctorNotFoundError, DatabaseError) as exc:
                    st.error(str(exc))

        st.markdown("##### Booked Slots (Protected)")
        if booked_slots:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Booking ID": b["booking_id"],
                            "Slot Time": b["slot_display"],
                            "Status": b["status"],
                        }
                        for b in booked_slots
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Booked slots cannot be edited or reopened directly from Slot Management.")
        else:
            st.caption("No confirmed bookings for this doctor.")

    with col_right:
        st.markdown("##### Open Slots (Block or Update)")
        if doc["formatted_slots"]:
            chosen_open = st.selectbox(
                "Select an open slot",
                options=[s["iso"] for s in doc["formatted_slots"]],
                format_func=lambda iso: format_slot_display(iso),
                key=f"open_slot_sel_{doc['id']}",
            )
            if st.button("Block selected slot", key=f"block_btn_{doc['id']}", use_container_width=True):
                try:
                    block_doctor_slot(doc["id"], chosen_open, db_path=db_path)
                    st.success(f"Blocked {format_slot_display(chosen_open)}.")
                    st.rerun()
                except (ValidationError, SlotUnavailableError, DoctorNotFoundError, DatabaseError) as exc:
                    st.error(str(exc))

            with st.form(f"update_slot_form_{doc['id']}"):
                new_d = st.date_input(
                    "New date",
                    value=datetime.now().date() + timedelta(days=3),
                    key=f"upd_d_{doc['id']}",
                )
                new_t = st.time_input(
                    "New time",
                    value=datetime.strptime("14:30", "%H:%M").time(),
                    key=f"upd_t_{doc['id']}",
                )
                if st.form_submit_button("Update slot time", use_container_width=True):
                    try:
                        new_iso = _combine_date_time_iso(new_d, new_t)
                        update_doctor_slot(doc["id"], chosen_open, new_iso, db_path=db_path)
                        st.success(
                            f"Updated slot to {format_slot_display(new_iso)}."
                        )
                        st.rerun()
                    except (ValidationError, SlotUnavailableError, DoctorNotFoundError, DatabaseError) as exc:
                        st.error(str(exc))
        else:
            st.caption("No open future slots available.")

        st.markdown("##### Blocked Slots")
        if doc["blocked_slots"]:
            chosen_blocked = st.selectbox(
                "Select blocked slot to reopen",
                options=doc["blocked_slots"],
                format_func=lambda iso: format_slot_display(iso),
                key=f"blocked_slot_sel_{doc['id']}",
            )
            if st.button("Reopen slot", key=f"unblock_btn_{doc['id']}", use_container_width=True):
                try:
                    unblock_doctor_slot(doc["id"], chosen_blocked, db_path=db_path)
                    st.success(f"Reopened {format_slot_display(chosen_blocked)}.")
                    st.rerun()
                except (ValidationError, SlotUnavailableError, DoctorNotFoundError, DatabaseError) as exc:
                    st.error(str(exc))
        else:
            st.caption("No blocked slots.")


def _render_audit_tab(db_path: Optional[str]) -> None:
    logs = list_audit_logs(db_path=db_path, limit=200)
    if not logs:
        st.info("No audit events recorded yet.")
        return

    action_types = ["All actions"] + sorted({str(l["action"]) for l in logs})
    selected_action = st.selectbox("Filter by action type", options=action_types)
    if selected_action != "All actions":
        logs = [l for l in logs if l["action"] == selected_action]

    df_logs = pd.DataFrame(logs).rename(
        columns={
            "id": "Event ID",
            "booking_id": "Appointment ID",
            "action": "Action",
            "timestamp": "Timestamp",
            "details": "Details (Privacy-Safe)",
        }
    )
    st.dataframe(df_logs, use_container_width=True, hide_index=True)


def render_admin_dashboard(
    settings: Settings,
    db_path: Optional[str] = None,
    on_back_to_patient=None,
) -> None:
    """Render Staff Portal login until authenticated, then the full Staff Dashboard."""
    back_callback = on_back_to_patient or (lambda: None)

    is_authenticated = (
        st.session_state.get("admin_authenticated", False)
        and st.session_state.get("admin_role") in {"staff", "admin"}
    )

    if not is_authenticated:
        _render_staff_login(settings=settings, on_back_to_patient=back_callback)
        return

    # Top dashboard navigation bar.
    h1, h2, h3, h4 = st.columns([4.2, 1.4, 0.9, 1.0], vertical_alignment="center")
    with h1:
        st.markdown(
            """
            <div class="mb-brand">
                <div class="mb-logo">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 5v14M5 12h14"/>
                    </svg>
                </div>
                <div>
                    <div class="mb-brand-title">MediBook AI — Staff Operations</div>
                    <div class="mb-brand-sub">Authenticated front-desk console · Phone numbers masked</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h2:
        if st.button("← Patient desk", key="dash_back_btn", use_container_width=True):
            back_callback()
    with h3:
        if st.button("↻ Refresh", key="dash_refresh_btn", use_container_width=True):
            st.rerun()
    with h4:
        if st.button("Sign out", key="dash_logout_btn", type="secondary", use_container_width=True):
            st.session_state["admin_authenticated"] = False
            st.session_state["admin_role"] = None
            st.rerun()

    st.markdown('<div style="height: 0.6rem;"></div>', unsafe_allow_html=True)

    # Load live data from the SAME SQLite database used by the patient desk.
    all_doctors = list_doctors(db_path=db_path, active_only=False)
    all_appointments = list_appointments(db_path=db_path, mask_pii=True)
    specialties = get_specialties(db_path=db_path, active_only=False)

    # Global dashboard filters.
    st.markdown("##### Filter Dashboard")
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        date_options = ["All dates"] + sorted(
            {a["appointment_date"] for a in all_appointments}
        )
        f_date = st.selectbox("Date", options=date_options, key="dash_filter_date")
    with fc2:
        doc_options = ["All doctors"] + [d["name"] for d in all_doctors]
        f_doctor = st.selectbox("Doctor", options=doc_options, key="dash_filter_doc")
    with fc3:
        spec_options = ["All specializations"] + specialties
        f_spec = st.selectbox("Specialization", options=spec_options, key="dash_filter_spec")
    with fc4:
        f_status = st.selectbox(
            "Appointment status",
            options=["All statuses", "Confirmed", "Cancelled"],
            key="dash_filter_status",
        )

    # Apply filters consistently across KPIs, charts, and tables.
    filtered_appts = all_appointments
    if f_date != "All dates":
        filtered_appts = [a for a in filtered_appts if a["appointment_date"] == f_date]
    if f_doctor != "All doctors":
        filtered_appts = [a for a in filtered_appts if a["doctor_name"] == f_doctor]
    if f_spec != "All specializations":
        filtered_appts = [a for a in filtered_appts if a["specialty"] == f_spec]
    if f_status != "All statuses":
        filtered_appts = [a for a in filtered_appts if a["status"] == f_status]

    filtered_docs = all_doctors
    if f_doctor != "All doctors":
        filtered_docs = [d for d in filtered_docs if d["name"] == f_doctor]
    if f_spec != "All specializations":
        filtered_docs = [d for d in filtered_docs if d["specialty"] == f_spec]

    today_str = datetime.now().strftime("%Y-%m-%d")
    now_iso = datetime.now().isoformat(timespec="seconds")

    total_appts = len(filtered_appts)
    today_appts = sum(1 for a in filtered_appts if a["appointment_date"] == today_str)
    upcoming_appts = sum(
        1 for a in filtered_appts if a["status"] == "Confirmed" and a["slot_time"] >= now_iso
    )
    cancelled_appts = sum(1 for a in filtered_appts if a["status"] == "Cancelled")
    total_docs = len(filtered_docs)
    open_slots_count = sum(
        len(d["available_slots"]) for d in filtered_docs if d["is_active"]
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.markdown(_render_kpi_card("Total appointments", total_appts, "navy"), unsafe_allow_html=True)
    k2.markdown(_render_kpi_card("Today's appointments", today_appts, "sky"), unsafe_allow_html=True)
    k3.markdown(_render_kpi_card("Upcoming", upcoming_appts, "teal"), unsafe_allow_html=True)
    k4.markdown(_render_kpi_card("Cancelled", cancelled_appts, "rose"), unsafe_allow_html=True)
    k5.markdown(_render_kpi_card("Doctors", total_docs, "slate"), unsafe_allow_html=True)
    k6.markdown(_render_kpi_card("Available slots", open_slots_count, "emerald"), unsafe_allow_html=True)

    st.markdown('<div style="height: 0.75rem;"></div>', unsafe_allow_html=True)

    tab_overview, tab_appts, tab_docs, tab_slots, tab_audit = st.tabs(
        ["Overview & Charts", "Appointments", "Doctors", "Slots", "Audit History"]
    )

    with tab_overview:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("#### Appointments by Doctor")
            if filtered_appts:
                df_a = pd.DataFrame(filtered_appts)
                doc_stats = df_a.groupby(["doctor_name", "status"]).size().unstack(fill_value=0)
                st.bar_chart(doc_stats, color=["#0D9488", "#E11D48"][: len(doc_stats.columns)])
            else:
                st.info("No appointments recorded for the selected filters.")
        with c2:
            st.markdown("#### Open Slot Capacity per Doctor")
            if filtered_docs:
                df_d = pd.DataFrame(
                    [
                        {
                            "Doctor": d["name"],
                            "Available Slots": len(d["available_slots"]) if d["is_active"] else 0,
                        }
                        for d in filtered_docs
                    ]
                )
                st.bar_chart(df_d.set_index("Doctor")["Available Slots"], color="#0F766E")
            else:
                st.info("No doctors match the current filters.")

    with tab_appts:
        _render_appointments_tab(filtered_appts, all_doctors, db_path)

    with tab_docs:
        _render_doctors_tab(all_doctors, db_path)

    with tab_slots:
        _render_slots_tab(all_doctors, db_path)

    with tab_audit:
        _render_audit_tab(db_path)
