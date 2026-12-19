"""Streamlit application for MediBook AI – Hospital Reception Desk & Staff Portal."""

from __future__ import annotations

from html import escape

import streamlit as st

from admin_dashboard import render_admin_dashboard
from agent import messages_to_history, run_agent_turn
from config import load_settings
from database import (
    DatabaseError,
    get_specialties,
    init_db,
    list_doctors,
)
from logger_config import setup_logging
from validation import format_slot_display

WELCOME_MESSAGE = (
    "Hello! I'm your MediBook reception assistant. I can help you find a doctor, "
    "compare available slots, or manage an existing appointment. What can I arrange for you today?"
)

CUSTOM_CSS = """
<style>
    /* Hide default Streamlit chrome & sidebar for a clean SaaS reception desk */
    header[data-testid="stHeader"] { display: none; }
    footer { display: none; }
    section[data-testid="stSidebar"] { display: none; }
    button[data-testid="collapsedControl"] { display: none; }

    .stApp {
        background-color: #F4F7F9;
        color: #0F1E36;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    }

    .block-container {
        max-width: 1280px;
        padding-top: 1.05rem;
        padding-bottom: 2.2rem;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
    }

    /* Top navigation bar */
    .mb-brand {
        display: flex;
        align-items: center;
        gap: 0.72rem;
    }

    .mb-logo {
        width: 38px;
        height: 38px;
        border-radius: 11px;
        background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.25);
        flex-shrink: 0;
    }

    .mb-brand-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0F1E36;
        line-height: 1.15;
        letter-spacing: -0.01em;
    }

    .mb-brand-sub {
        font-size: 0.78rem;
        color: #64748B;
        font-weight: 500;
    }

    .mb-live-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        background-color: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
        border-radius: 999px;
        padding: 0.34rem 0.8rem;
        font-size: 0.78rem;
        font-weight: 600;
        white-space: nowrap;
    }

    .mb-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10B981;
        display: inline-block;
    }

    .mb-divider {
        height: 1px;
        background-color: #E2E8F0;
        margin: 0.75rem 0 1.25rem 0;
    }

    /* Reception desk panel styling */
    .mb-desk-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
        padding-bottom: 0.65rem;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 0.75rem;
    }

    .mb-desk-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0F1E36;
    }

    .mb-desk-meta {
        display: flex;
        align-items: center;
        gap: 0.38rem;
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.14rem;
    }

    .mb-scheduling-pill {
        background-color: #F1F5F9;
        color: #334155;
        border: 1px solid #CBD5E1;
        border-radius: 999px;
        padding: 0.24rem 0.68rem;
        font-size: 0.74rem;
        font-weight: 600;
        white-space: nowrap;
    }

    .mb-safety-banner {
        background-color: #F0FDFA;
        border: 1px solid #99F6E4;
        border-left: 3px solid #0D9488;
        color: #115E59;
        border-radius: 10px;
        padding: 0.58rem 0.82rem;
        font-size: 0.8rem;
        line-height: 1.45;
        margin-bottom: 0.85rem;
    }

    /* Chat bubbles */
    .mb-chat-row {
        display: flex;
        width: 100%;
        margin-bottom: 0.72rem;
    }

    .mb-chat-row-user {
        justify-content: flex-end;
    }

    .mb-chat-row-assistant {
        justify-content: flex-start;
    }

    .mb-bubble {
        max-width: 84%;
        padding: 0.72rem 0.96rem;
        border-radius: 14px;
        font-size: 0.91rem;
        line-height: 1.5;
        word-wrap: break-word;
    }

    .mb-bubble-user {
        background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%);
        color: #FFFFFF;
        border-bottom-right-radius: 4px;
        box-shadow: 0 3px 10px rgba(13, 148, 136, 0.2);
    }

    .mb-bubble-assistant {
        background-color: #FFFFFF;
        color: #0F1E36;
        border: 1px solid #E2E8F0;
        border-bottom-left-radius: 4px;
        box-shadow: 0 2px 6px rgba(15, 30, 54, 0.04);
    }

    .mb-bubble-sender {
        font-size: 0.7rem;
        font-weight: 700;
        color: #0F766E;
        letter-spacing: 0.02em;
        margin-bottom: 0.22rem;
        text-transform: uppercase;
    }

    /* Doctor Directory cards */
    .mb-dir-heading {
        font-size: 1.32rem;
        font-weight: 700;
        color: #0F1E36;
        margin: 0;
        letter-spacing: -0.02em;
    }

    .mb-dir-sub {
        font-size: 0.86rem;
        color: #475569;
        margin: 0.25rem 0 0.85rem 0;
        line-height: 1.48;
    }

    .mb-doc-head {
        display: flex;
        align-items: flex-start;
        gap: 0.78rem;
        margin-bottom: 0.55rem;
    }

    .mb-avatar {
        width: 48px;
        height: 48px;
        border-radius: 13px;
        background: linear-gradient(135deg, #0F1E36 0%, #0F766E 100%);
        color: #FFFFFF;
        font-weight: 700;
        font-size: 0.96rem;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        box-shadow: 0 4px 10px rgba(15, 30, 54, 0.14);
    }

    .mb-doc-name {
        font-size: 1rem;
        font-weight: 700;
        color: #0F1E36;
        line-height: 1.2;
    }

    .mb-doc-desig {
        font-size: 0.81rem;
        color: #475569;
        margin-top: 0.12rem;
    }

    .mb-badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin-top: 0.38rem;
    }

    .mb-spec-badge {
        background-color: #CCFBF1;
        color: #0F766E;
        border-radius: 999px;
        padding: 0.14rem 0.56rem;
        font-size: 0.72rem;
        font-weight: 600;
    }

    .mb-exp-badge {
        background-color: #F1F5F9;
        color: #334155;
        border-radius: 999px;
        padding: 0.14rem 0.56rem;
        font-size: 0.72rem;
        font-weight: 600;
    }

    .mb-doc-desc {
        font-size: 0.82rem;
        color: #475569;
        line-height: 1.48;
        margin: 0.35rem 0 0.55rem 0;
    }

    .mb-slot-chip {
        display: inline-block;
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        color: #0F1E36;
        border-radius: 8px;
        padding: 0.2rem 0.52rem;
        font-size: 0.74rem;
        font-weight: 500;
        margin: 0.12rem 0.22rem 0.12rem 0;
    }

    /* Staff Portal Login split card */
    .mb-login-left {
        background: linear-gradient(155deg, #0F1E36 0%, #162B4D 65%, #11444D 100%);
        color: #FFFFFF;
        border-radius: 16px;
        padding: 2.3rem 2rem;
        min-height: 410px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 14px 30px rgba(15, 30, 54, 0.16);
    }

    .mb-login-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        background: rgba(45, 212, 191, 0.14);
        border: 1px solid rgba(45, 212, 191, 0.35);
        color: #99F6E4;
        border-radius: 999px;
        padding: 0.28rem 0.72rem;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 1.15rem;
    }

    .mb-login-heading {
        font-size: 1.85rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.2;
        margin: 0 0 0.75rem 0;
        letter-spacing: -0.02em;
    }

    .mb-login-desc {
        font-size: 0.92rem;
        color: #CBD5E1;
        line-height: 1.55;
        margin: 0;
    }

    .mb-login-features {
        margin-top: 1.8rem;
        display: flex;
        flex-direction: column;
        gap: 0.95rem;
    }

    .mb-login-feature-row {
        display: flex;
        align-items: flex-start;
        gap: 0.72rem;
    }

    .mb-feature-icon {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: rgba(45, 212, 191, 0.14);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }

    .mb-feature-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #F8FAFC;
    }

    .mb-feature-sub {
        font-size: 0.78rem;
        color: #94A3B8;
        margin-top: 0.12rem;
    }

    .mb-login-right-head {
        padding: 0.65rem 0.25rem 0.5rem 0.25rem;
    }

    .mb-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        color: #0D9488;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }

    .mb-login-right-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F1E36;
        margin: 0 0 0.45rem 0;
        letter-spacing: -0.02em;
    }

    .mb-login-right-desc {
        font-size: 0.86rem;
        color: #475569;
        line-height: 1.5;
        margin: 0 0 0.85rem 0;
    }

    /* Staff Dashboard KPI cards */
    .mb-kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        box-shadow: 0 2px 6px rgba(15, 30, 54, 0.04);
    }

    .mb-kpi-label {
        font-size: 0.75rem;
        color: #64748B;
        font-weight: 600;
        margin-bottom: 0.28rem;
    }

    .mb-kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        line-height: 1.1;
    }

    .mb-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 2px 6px rgba(15, 30, 54, 0.04);
    }

    .mb-status-ok {
        background-color: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
        border-radius: 999px;
        padding: 0.14rem 0.58rem;
        font-size: 0.73rem;
        font-weight: 600;
    }

    .mb-status-cancel {
        background-color: #FFF1F2;
        color: #BE123C;
        border: 1px solid #FECDD3;
        border-radius: 999px;
        padding: 0.14rem 0.58rem;
        font-size: 0.73rem;
        font-weight: 600;
    }

    /* Streamlit native container card polish */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 16px !important;
        border-color: #E2E8F0 !important;
        background-color: #FFFFFF !important;
        box-shadow: 0 4px 16px rgba(15, 30, 54, 0.05);
    }

    /* Teal primary buttons */
    button[kind="primary"] {
        background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%) !important;
        border: none !important;
        color: #FFFFFF !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        box-shadow: 0 3px 10px rgba(13, 148, 136, 0.22);
    }

    button[kind="primary"]:hover {
        filter: brightness(1.05);
    }

    button[kind="secondary"] {
        border-radius: 10px !important;
        font-weight: 600 !important;
        border-color: #CBD5E1 !important;
        color: #0F1E36 !important;
    }

    /* Mobile responsiveness */
    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.75rem;
            padding-right: 0.75rem;
        }
        .mb-bubble {
            max-width: 94%;
        }
        .mb-login-left {
            min-height: auto;
            margin-bottom: 1rem;
        }
    }
</style>
"""


def _format_chat_html(text: str) -> str:
    """Safely escape user/assistant content while preserving line breaks."""
    return escape(str(text)).replace("\n", "<br/>")


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {"role": "assistant", "content": WELCOME_MESSAGE}
        ]
    if "pending_prompt" not in st.session_state:
        st.session_state["pending_prompt"] = None
    if "active_view" not in st.session_state:
        qp_view = st.query_params.get("view", "patient")
        st.session_state["active_view"] = "staff" if qp_view == "staff" else "patient"
    if "last_chat_error" not in st.session_state:
        st.session_state["last_chat_error"] = None


def _switch_view(target: str) -> None:
    st.session_state["active_view"] = target
    st.query_params["view"] = target
    st.rerun()


def _process_user_prompt(user_text: str, settings, db_path: str) -> None:
    """Append the user turn, invoke the LangChain agent, and refresh state."""
    history_messages = [
        m for m in st.session_state["messages"] if m["content"] != WELCOME_MESSAGE
    ]
    lc_history = messages_to_history(history_messages)

    st.session_state["messages"].append({"role": "user", "content": user_text})

    with st.spinner("Checking schedule and preparing response..."):
        result = run_agent_turn(
            user_message=user_text,
            chat_history=lc_history,
            settings=settings,
            db_path=db_path,
        )

    if result["error"]:
        st.session_state["last_chat_error"] = result["output"]
        st.session_state["messages"].append(
            {"role": "assistant", "content": result["output"]}
        )
    else:
        st.session_state["last_chat_error"] = None
        st.session_state["messages"].append(
            {"role": "assistant", "content": result["output"]}
        )


def _render_top_navbar() -> None:
    c_brand, c_status, c_portal = st.columns([4.2, 1.5, 1.25], vertical_alignment="center")
    with c_brand:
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
                    <div class="mb-brand-sub">Hospital reception desk</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_status:
        st.markdown(
            """
            <div style="display:flex; justify-content:flex-end;">
                <span class="mb-live-pill">
                    <span class="mb-dot"></span>
                    Clinic schedule live
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_portal:
        if st.button("🔒 Staff portal", key="open_staff_portal_btn", use_container_width=True):
            _switch_view("staff")

    st.markdown('<div class="mb-divider"></div>', unsafe_allow_html=True)


def _render_patient_desk(settings, db_path: str) -> None:
    _render_top_navbar()

    # Check whether a slot click or quick-prompt needs immediate processing.
    queued_prompt = st.session_state.pop("pending_prompt", None)
    if queued_prompt:
        _process_user_prompt(queued_prompt, settings=settings, db_path=db_path)

    left_col, right_col = st.columns([1.48, 1.0], gap="large")

    # ── LEFT COLUMN (~60%): AI Patient Reception Desk ─────────────────────
    with left_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="mb-desk-header">
                    <div>
                        <div class="mb-desk-title">Patient reception desk</div>
                        <div class="mb-desk-meta">
                            <span class="mb-dot"></span>
                            <span>Available now · English</span>
                        </div>
                    </div>
                    <span class="mb-scheduling-pill">Scheduling only</span>
                </div>
                <div class="mb-safety-banner">
                    <strong>Safety notice:</strong> Reception and scheduling only. No diagnosis, prescriptions, treatment advice, or report interpretation. For emergencies in India, call <strong>112</strong>.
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
                    f"**API key required:** Set `{env_name}` in `.env` or Streamlit Secrets to enable live AI responses. "
                    "Doctor cards and slots on the right are live from SQLite."
                )

            if st.session_state.get("last_chat_error"):
                st.error(st.session_state["last_chat_error"])

            # Scrollable conversation area with left/right aligned rounded bubbles.
            with st.container(height=450, border=False):
                for msg in st.session_state["messages"]:
                    role = msg.get("role", "assistant")
                    body_html = _format_chat_html(msg.get("content", ""))
                    if role == "user":
                        st.markdown(
                            f"""
                            <div class="mb-chat-row mb-chat-row-user">
                                <div class="mb-bubble mb-bubble-user">{body_html}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="mb-chat-row mb-chat-row-assistant">
                                <div class="mb-bubble mb-bubble-assistant">
                                    <div class="mb-bubble-sender">MediBook AI</div>
                                    {body_html}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            # Quick helper actions above the composer.
            q1, q2, q3, q4 = st.columns([1.25, 1.15, 1.2, 0.95])
            with q1:
                if st.button("Find cardiologist", key="qp_cardio", use_container_width=True):
                    st.session_state["pending_prompt"] = (
                        "I would like to find a cardiologist and check available slots."
                    )
                    st.rerun()
            with q2:
                if st.button("All open slots", key="qp_slots", use_container_width=True):
                    st.session_state["pending_prompt"] = (
                        "Please list all active doctors and their currently available slots."
                    )
                    st.rerun()
            with q3:
                if st.button("Check status", key="qp_status", use_container_width=True):
                    st.session_state["pending_prompt"] = (
                        "I want to check the status of my existing appointment."
                    )
                    st.rerun()
            with q4:
                if st.button("New chat", key="qp_reset", use_container_width=True):
                    st.session_state["messages"] = [
                        {"role": "assistant", "content": WELCOME_MESSAGE}
                    ]
                    st.session_state["last_chat_error"] = None
                    st.rerun()

            # Embedded input composer + Send button.
            with st.form("reception_chat_form", clear_on_submit=True):
                inp_col, send_col = st.columns([4.6, 1.1], vertical_alignment="center")
                with inp_col:
                    user_text = st.text_input(
                        "Message",
                        placeholder="Ask for a doctor, compare slots, book, cancel, or reschedule...",
                        label_visibility="collapsed",
                    )
                with send_col:
                    sent = st.form_submit_button(
                        "Send",
                        type="primary",
                        use_container_width=True,
                    )
                if sent and user_text.strip():
                    st.session_state["pending_prompt"] = user_text.strip()
                    st.rerun()

    # ── RIGHT COLUMN (~40%): Doctor Directory ─────────────────────────────
    with right_col:
        st.markdown(
            """
            <h2 class="mb-dir-heading">Find the right care team.</h2>
            <p class="mb-dir-sub">
                Every slot below is read from the seeded hospital schedule. Choose a time to review and confirm.
            </p>
            """,
            unsafe_allow_html=True,
        )

        try:
            specialties = get_specialties(db_path=db_path, active_only=True)
            filter_choice = st.selectbox(
                "Filter by specialization",
                options=["All specialties"] + specialties,
                label_visibility="collapsed",
                key="dir_specialty_filter",
            )
            query_spec = "" if filter_choice == "All specialties" else filter_choice
            doctors = list_doctors(
                specialty=query_spec,
                db_path=db_path,
                active_only=True,
            )
        except DatabaseError:
            st.error("Unable to load the hospital doctor directory right now.")
            doctors = []

        if not doctors:
            st.info("No active doctors available for the selected specialty.")
            return

        with st.container(height=575, border=False):
            for doc in doctors:
                slots = doc["formatted_slots"]
                if slots:
                    chips_html = "".join(
                        f'<span class="mb-slot-chip">{escape(s["display"])}</span>'
                        for s in slots
                    )
                else:
                    chips_html = (
                        '<span style="font-size:0.78rem; color:#64748B;">'
                        "No open slots currently available</span>"
                    )

                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div class="mb-doc-head">
                            <div class="mb-avatar">{escape(doc['avatar_initials'])}</div>
                            <div>
                                <div class="mb-doc-name">{escape(doc['name'])}</div>
                                <div class="mb-doc-desig">{escape(doc['designation'])}</div>
                                <div class="mb-badge-row">
                                    <span class="mb-spec-badge">{escape(doc['specialty'])}</span>
                                    <span class="mb-exp-badge">{doc['experience_years']} yrs exp</span>
                                </div>
                            </div>
                        </div>
                        <p class="mb-doc-desc">{escape(doc['description'])}</p>
                        <div style="margin-bottom:0.45rem;">{chips_html}</div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if slots:
                        sc1, sc2 = st.columns([1.85, 1.15], vertical_alignment="center")
                        with sc1:
                            chosen_iso = st.selectbox(
                                f"Slot for {doc['name']}",
                                options=[s["iso"] for s in slots],
                                format_func=lambda iso: format_slot_display(iso),
                                label_visibility="collapsed",
                                key=f"dir_slot_sel_{doc['id']}",
                            )
                        with sc2:
                            if st.button(
                                "Choose a slot",
                                key=f"dir_choose_btn_{doc['id']}",
                                type="primary",
                                use_container_width=True,
                            ):
                                # Re-verify live slot availability in SQLite before passing to agent.
                                fresh = list_doctors(
                                    specialty=doc["name"],
                                    db_path=db_path,
                                    active_only=True,
                                )
                                fresh_slots = (
                                    fresh[0]["available_slots"] if fresh else []
                                )
                                if chosen_iso not in fresh_slots:
                                    st.error(
                                        "Sorry, that slot was just taken. Please pick another time."
                                    )
                                    st.rerun()
                                else:
                                    readable = format_slot_display(chosen_iso)
                                    st.session_state["pending_prompt"] = (
                                        f"I selected {doc['name']} ({doc['specialty']}) on "
                                        f"{readable} [slot_time: {chosen_iso}]. Please confirm "
                                        "this slot is still available and ask for the details needed to book."
                                    )
                                    st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="MediBook AI – Hospital Reception Desk",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="collapsed",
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

    if st.session_state["active_view"] == "staff":
        render_admin_dashboard(
            settings=settings,
            db_path=db_path,
            on_back_to_patient=lambda: _switch_view("patient"),
        )
        return

    _render_patient_desk(settings=settings, db_path=db_path)


if __name__ == "__main__":
    main()
