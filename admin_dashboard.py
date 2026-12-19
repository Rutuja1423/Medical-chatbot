"""Role-gated Admin Analytics Dashboard for MediBook AI.

Displays aggregate appointment statistics without exposing patient phone numbers
or unmasked personal information.
"""

from __future__ import annotations

import hmac
from typing import Optional

import pandas as pd
import streamlit as st

from config import Settings
from database import list_appointments, list_audit_logs, list_doctors


def _verify_credentials(
    username: str,
    password: str,
    settings: Settings,
) -> bool:
    """Verify administrator credentials using constant-time comparison."""
    if not settings.is_admin_enabled():
        return False
    user_ok = hmac.compare_digest(username.strip(), settings.admin_username or "")
    pass_ok = hmac.compare_digest(password, settings.admin_password or "")
    return user_ok and pass_ok


def render_admin_dashboard(settings: Settings, db_path: Optional[str] = None) -> None:
    """Render the authenticated hospital administration dashboard."""
    st.markdown(
        """
        <div class="med-header">
            <h1 style="margin:0; font-size:1.85rem; color:#FFFFFF;">📊 MediBook AI – Admin Dashboard</h1>
            <p style="margin:0.35rem 0 0 0; color:#E8F5E9; font-size:0.98rem;">
                Operational overview of appointments, doctor capacity, and audit activity.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not settings.is_admin_enabled():
        st.info(
            "The Admin Dashboard is currently disabled because `ADMIN_USERNAME` and "
            "`ADMIN_PASSWORD` are not configured. Set both in your `.env` file or "
            "Streamlit Secrets to enable administrator access."
        )
        return

    # Simple session-based RBAC gate.
    is_authenticated = (
        st.session_state.get("admin_authenticated", False)
        and st.session_state.get("admin_role") == "admin"
    )

    if not is_authenticated:
        st.markdown("### Administrator Sign In")
        st.caption("Authorized hospital staff only. Patient phone numbers are never displayed.")
        with st.form("admin_login_form", clear_on_submit=True):
            username = st.text_input("Username", placeholder="Enter admin username")
            password = st.text_input(
                "Password", type="password", placeholder="Enter admin password"
            )
            submitted = st.form_submit_button("Sign In", type="primary")
            if submitted:
                if _verify_credentials(username, password, settings):
                    st.session_state["admin_authenticated"] = True
                    st.session_state["admin_role"] = "admin"
                    st.rerun()
                else:
                    st.error("Invalid administrator credentials.")
        return

    # Top action bar for authenticated admin.
    top_col1, top_col2 = st.columns([5, 1])
    with top_col1:
        st.caption("Signed in as **Administrator** (`role: admin`) — PII masked.")
    with top_col2:
        if st.button("Sign Out", use_container_width=True):
            st.session_state["admin_authenticated"] = False
            st.session_state["admin_role"] = None
            st.rerun()

    appointments = list_appointments(db_path=db_path, mask_pii=True)
    doctors = list_doctors(db_path=db_path)
    audit_logs = list_audit_logs(db_path=db_path, limit=50)

    df_appts = pd.DataFrame(appointments)
    df_doctors = pd.DataFrame(
        [
            {
                "Doctor": doc["name"],
                "Specialty": doc["specialty"],
                "Available Slots": len(doc["available_slots"]),
            }
            for doc in doctors
        ]
    )

    total_appts = len(df_appts)
    confirmed_appts = (
        int((df_appts["status"] == "Confirmed").sum()) if total_appts else 0
    )
    cancelled_appts = (
        int((df_appts["status"] == "Cancelled").sum()) if total_appts else 0
    )
    total_open_slots = (
        int(df_doctors["Available Slots"].sum()) if not df_doctors.empty else 0
    )

    # KPI Cards.
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Total Appointments", total_appts)
    kpi2.metric("Confirmed", confirmed_appts)
    kpi3.metric("Cancelled", cancelled_appts)
    kpi4.metric("Open Future Slots", total_open_slots)

    st.divider()

    # Doctor-wise stats & open slot capacity.
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Doctor-wise Appointments")
        if total_appts:
            doc_stats = (
                df_appts.groupby(["doctor_name", "status"])
                .size()
                .unstack(fill_value=0)
            )
            st.bar_chart(doc_stats, color=["#2E7D32", "#EF5350"][: len(doc_stats.columns)])
        else:
            st.info("No appointments recorded yet.")

    with chart_col2:
        st.subheader("Available Slots per Doctor")
        if not df_doctors.empty:
            st.bar_chart(
                df_doctors.set_index("Doctor")["Available Slots"],
                color="#1B8A5A",
            )
        else:
            st.info("No doctors found in database.")

    st.divider()

    # Daily & Monthly trends.
    trend_col1, trend_col2 = st.columns(2)
    if total_appts:
        df_appts["slot_dt"] = pd.to_datetime(df_appts["slot_time"], errors="coerce")
        df_valid = df_appts.dropna(subset=["slot_dt"]).copy()
    else:
        df_valid = pd.DataFrame()

    with trend_col1:
        st.subheader("Daily Appointment Trend")
        if not df_valid.empty:
            df_valid["date"] = df_valid["slot_dt"].dt.strftime("%Y-%m-%d")
            daily = df_valid.groupby("date").size().sort_index()
            st.line_chart(daily, color="#2E7D32")
        else:
            st.info("Insufficient data for daily trend.")

    with trend_col2:
        st.subheader("Monthly Appointment Trend")
        if not df_valid.empty:
            df_valid["month"] = df_valid["slot_dt"].dt.strftime("%Y-%m")
            monthly = df_valid.groupby("month").size().sort_index()
            st.bar_chart(monthly, color="#66BB6A")
        else:
            st.info("Insufficient data for monthly trend.")

    st.divider()

    # Appointment history (PII masked, no phone numbers).
    st.subheader("Appointment History (Anonymized)")
    if total_appts:
        display_df = df_appts[
            ["booking_id", "patient_name", "doctor_name", "slot_display", "status", "created_at"]
        ].rename(
            columns={
                "booking_id": "Booking ID",
                "patient_name": "Patient (Masked)",
                "doctor_name": "Doctor",
                "slot_display": "Appointment Time",
                "status": "Status",
                "created_at": "Created At",
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info("Appointment history will appear here once patients start booking.")

    with st.expander("Recent Audit Logs"):
        if audit_logs:
            st.dataframe(
                pd.DataFrame(audit_logs),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No audit log entries recorded yet.")
