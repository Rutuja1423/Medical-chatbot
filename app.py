"""Streamlit web application for MediBook AI – Smart Appointment Assistant."""

from __future__ import annotations

import streamlit as st

from admin_dashboard import render_admin_dashboard
from agent import messages_to_history, run_agent_turn
from config import load_settings
from database import (
    DatabaseError,
    get_specialties,
    init_db,
    list_appointments,
    list_doctors,
)
from logger_config import setup_logging

WELCOME_MESSAGE = (
    "👋 Hello! Welcome to **MediBook AI**, your smart hospital appointment assistant.\n\n"
    "I can help you:\n"
    "- 🔍 **Find doctors** by specialty and check live available slots\n"
    "- 📅 **Book** a new hospital appointment\n"
    "- 🔄 **Reschedule** an existing appointment\n"
    "- ❌ **Cancel** an appointment\n"
    "- 📋 **Check booking status** (with booking ID & registered phone verification)\n\n"
    "*Please note: I am an appointment assistant and cannot provide medical advice, "
    "diagnoses, or prescriptions. For emergencies in India, call **112** immediately.*\n\n"
    "How may I assist you today?"
)

QUICK_PROMPTS: tuple[tuple[str, str], ...] = (
    ("🫀 Find a Cardiologist", "I want to see available cardiologists and their slots."),
    ("🩺 All Doctors & Slots", "Please show all available doctors and appointment slots."),
    ("📋 Check Status", "I want to check the status of my existing booking."),
    ("🔄 Reschedule", "I would like to reschedule my appointment."),
)

CUSTOM_CSS = """
<style>
    /* Global calm healthcare background & spacing */
    .stApp {
        background-color: #F1F8E9;
        color: #1B3A24;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1080px;
    }

    /* Gradient hospital header */
    .med-header {
        background: linear-gradient(135deg, #2E7D32 0%, #1B8A5A 100%);
        padding: 1.35rem 1.75rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 6px 18px rgba(46, 125, 50, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.15);
    }

    .med-header h1 {
        color: #FFFFFF;
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
        letter-spacing: -0.01em;
    }

    .med-header p {
        color: #E8F5E9;
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
    }

    .med-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        color: #FFFFFF;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-top: 0.65rem;
        border: 1px solid rgba(255, 255, 255, 0.25);
    }

    /* Chat message cards */
    div[data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 2px 8px rgba(27, 58, 36, 0.06);
        border: 1px solid #DCEAD8;
    }

    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background-color: #DCF0DC;
        border-color: #B7DFB9;
    }

    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        background-color: #FFFFFF;
        border-color: #DCEAD8;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #D5E5D2;
    }

    .sidebar-card {
        background-color: #F7FBF5;
        border: 1px solid #DCEAD8;
        border-radius: 12px;
        padding: 0.7rem 0.85rem;
        margin-bottom: 0.65rem;
    }

    .sidebar-card-title {
        font-weight: 700;
        color: #1B3A24;
        font-size: 0.92rem;
        margin-bottom: 0.15rem;
    }

    .sidebar-specialty {
        display: inline-block;
        background-color: #E8F5E9;
        color: #2E7D32;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
        margin-bottom: 0.4rem;
    }

    .slot-chip {
        display: inline-block;
        background-color: #FFFFFF;
        border: 1px solid #A5D6A7;
        color: #1B5E20;
        border-radius: 8px;
        padding: 0.16rem 0.48rem;
        font-size: 0.74rem;
        margin: 0.12rem 0.18rem 0.12rem 0;
    }

    .status-confirmed {
        display: inline-block;
        background-color: #E8F5E9;
        color: #2E7D32;
        border: 1px solid #81C784;
        border-radius: 999px;
        padding: 0.08rem 0.5rem;
        font-size: 0.72rem;
        font-weight: 600;
    }

    .status-cancelled {
        display: inline-block;
        background-color: #FFEBEE;
        color: #C62828;
        border: 1px solid #EF9A9A;
        border-radius: 999px;
        padding: 0.08rem 0.5rem;
        font-size: 0.72rem;
        font-weight: 600;
    }

    .emergency-box {
        background-color: #FFF8E1;
        border-left: 4px solid #E65100;
        border-radius: 8px;
        padding: 0.65rem 0.8rem;
        font-size: 0.82rem;
        color: #4E342E;
        margin-top: 0.5rem;
    }

    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
    }
</style>
"""


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {"role": "assistant", "content": WELCOME_MESSAGE}
        ]
    if "pending_prompt" not in st.session_state:
        st.session_state["pending_prompt"] = None


def _render_sidebar(settings, db_path: str) -> str:
    """Render navigation, live doctor slots, bookings summary, and hospital info."""
    with st.sidebar:
        st.markdown("## 🏥 MediBook AI")
        page = st.radio(
            "Navigation",
            options=["Patient Assistant", "Admin Dashboard"],
            index=0,
            label_visibility="collapsed",
        )
        st.divider()

        # Section 1: Available Doctors & Slots
        col_d1, col_d2 = st.columns([3, 1])
        with col_d1:
            st.markdown("### 👨‍⚕️ Available Doctors")
        with col_d2:
            if st.button("↻", key="refresh_doctors", help="Refresh doctor availability"):
                st.rerun()

        try:
            doctors = list_doctors(db_path=db_path)
            if not doctors:
                st.info("No doctors are currently listed.")
            else:
                for doc in doctors:
                    slots = doc["formatted_slots"]
                    if slots:
                        slot_html = "".join(
                            f'<span class="slot-chip">{s["display"]}</span>'
                            for s in slots
                        )
                    else:
                        slot_html = '<span style="font-size:0.78rem; color:#757575;">No open slots</span>'
                    st.markdown(
                        f"""
                        <div class="sidebar-card">
                            <div class="sidebar-card-title">{doc['name']}</div>
                            <div class="sidebar-specialty">{doc['specialty']}</div>
                            <div>{slot_html}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        except DatabaseError:
            st.error("Unable to load doctors right now.")

        st.divider()

        # Section 2: My Bookings (privacy-safe: no phone numbers shown)
        col_b1, col_b2 = st.columns([3, 1])
        with col_b1:
            st.markdown("### 📋 My Bookings")
        with col_b2:
            if st.button("↻", key="refresh_bookings", help="Refresh bookings"):
                st.rerun()

        try:
            appointments = list_appointments(db_path=db_path, mask_pii=True)
            if not appointments:
                st.caption("No appointments booked yet.")
            else:
                for appt in appointments[:8]:
                    status = appt["status"]
                    badge_cls = (
                        "status-confirmed" if status == "Confirmed" else "status-cancelled"
                    )
                    st.markdown(
                        f"""
                        <div class="sidebar-card">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <strong style="font-size:0.83rem; color:#1B3A24;">{appt['booking_id']}</strong>
                                <span class="{badge_cls}">{status}</span>
                            </div>
                            <div style="font-size:0.8rem; color:#2E4A35; margin-top:0.2rem;">
                                {appt['doctor_name']}
                            </div>
                            <div style="font-size:0.76rem; color:#55705B;">
                                {appt['slot_display']}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                if len(appointments) > 8:
                    st.caption(f"Showing 8 most recent of {len(appointments)} bookings.")
                st.caption("Phone numbers are hidden for patient privacy.")
        except DatabaseError:
            st.error("Unable to load bookings right now.")

        st.divider()

        # Section 3: Hospital Information
        st.markdown("### 🏨 Hospital Information")
        try:
            specialties = get_specialties(db_path=db_path)
            specialties_text = ", ".join(specialties) if specialties else "General"
        except DatabaseError:
            specialties_text = "Cardiology, Dermatology, General"

        st.markdown(
            f"""
            **{settings.hospital_name}**  
            **Specialties:** {specialties_text}  
            **Assistant:** AI receptionist for booking, rescheduling, cancellation, and status checks only.
            """
        )
        st.markdown(
            f"""
            <div class="emergency-box">
                <strong>🚨 Emergency Disclaimer:</strong><br/>
                This assistant does not provide medical advice or diagnoses. For emergencies in India, call <strong>{settings.emergency_number}</strong> or visit the nearest emergency room immediately.
            </div>
            """,
            unsafe_allow_html=True,
        )

    return page


def _handle_user_message(user_text: str, settings, db_path: str) -> None:
    """Append the user turn, invoke the LangChain agent, and refresh UI state."""
    # Build chat_history from messages prior to the new user prompt.
    history_messages = [
        m for m in st.session_state["messages"] if m["content"] != WELCOME_MESSAGE
    ]
    lc_history = messages_to_history(history_messages)

    st.session_state["messages"].append({"role": "user", "content": user_text})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_text)

    with st.chat_message("assistant", avatar="🏥"):
        with st.spinner("Agent is thinking..."):
            result = run_agent_turn(
                user_message=user_text,
                chat_history=lc_history,
                settings=settings,
                db_path=db_path,
            )
        reply = result["output"]
        if result["error"]:
            st.error(reply)
        else:
            st.markdown(reply)

    st.session_state["messages"].append({"role": "assistant", "content": reply})

    # Re-run cleanly when database tools ran so sidebar availability & bookings stay live.
    if result.get("tools_used"):
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="MediBook AI – Smart Appointment Assistant",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    settings = load_settings()
    setup_logging(settings.log_level)

    try:
        db_path = init_db(settings.resolved_database_path())
    except DatabaseError as exc:
        st.error(f"Database initialization failed: {exc}")
        st.stop()

    _init_session_state()
    page = _render_sidebar(settings, db_path)

    if page == "Admin Dashboard":
        render_admin_dashboard(settings=settings, db_path=db_path)
        return

    # Header card.
    provider_label = (
        f"OpenAI · {settings.model_name}"
        if settings.llm_provider == "openai"
        else f"Google Gemini · {settings.model_name}"
    )
    st.markdown(
        f"""
        <div class="med-header">
            <h1>🏥 MediBook AI – Smart Appointment Assistant</h1>
            <p>Your intelligent assistant for hassle-free hospital appointments.</p>
            <span class="med-badge">● Live SQLite Availability &nbsp;|&nbsp; {provider_label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not settings.active_api_key():
        env_name = (
            "OPENAI_API_KEY"
            if settings.llm_provider == "openai"
            else "GOOGLE_API_KEY"
        )
        st.warning(
            f"**API key required:** `{env_name}` is not configured yet. "
            "Add it to your `.env` file (or Streamlit Settings → Secrets) to enable live chat responses. "
            "You can still explore live doctors and slots in the sidebar."
        )

    # Action bar: quick prompts & clear conversation.
    action_cols = st.columns([1.2, 1.2, 1, 0.9, 0.9])
    for idx, (label, prompt_text) in enumerate(QUICK_PROMPTS):
        with action_cols[idx]:
            if st.button(label, key=f"quick_{idx}", use_container_width=True):
                st.session_state["pending_prompt"] = prompt_text
    with action_cols[4]:
        if st.button("🗑️ Clear Chat", key="clear_chat", use_container_width=True):
            st.session_state["messages"] = [
                {"role": "assistant", "content": WELCOME_MESSAGE}
            ]
            st.session_state["pending_prompt"] = None
            st.rerun()

    # Render conversation history.
    for msg in st.session_state["messages"]:
        avatar = "🧑" if msg["role"] == "user" else "🏥"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

    # Handle quick-prompt click or chat input.
    queued = st.session_state.pop("pending_prompt", None)
    user_input = st.chat_input(
        "Ask about doctors, book, reschedule, cancel, or check booking status..."
    )
    active_prompt = user_input or queued

    if active_prompt:
        _handle_user_message(active_prompt, settings=settings, db_path=db_path)


if __name__ == "__main__":
    main()
