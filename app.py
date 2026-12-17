"""
Streamlit UI for the Real-Time Agentic AI Travel Planner.
Run locally with:
    streamlit run app.py

For Vercel deployment, the FastAPI + Web frontend entrypoint is api/index.py + public/.
"""

from __future__ import annotations

import html
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv

from src.planner import (
    ALL_PROVIDERS,
    VALID_INTERESTS,
    VALID_PACES,
    VALID_PROFILES,
    generate_travel_plan,
    get_provider_status,
    get_recommended_trips,
    parse_inr_number,
)

load_dotenv()


def inject_dark_css() -> None:
    """Inject sleek dark-mode styling."""
    st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(180deg, #0f121b 0%, #161b2b 100%);
                color: #e8ecff;
            }
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            header {visibility: visible;}
            section[data-testid="stSidebar"] {
                width: 410px !important;
                min-width: 410px !important;
            }
            @media (max-width: 1200px) {
                section[data-testid="stSidebar"] {
                    width: 340px !important;
                    min-width: 340px !important;
                }
            }
            .hero {
                background: linear-gradient(140deg, #10182c 0%, #243b6a 100%);
                border: 1px solid #304a85;
                border-radius: 16px;
                padding: 1.2rem 1.4rem;
                margin-bottom: 1rem;
                box-shadow: 0 6px 22px rgba(0, 0, 0, 0.28);
            }
            .hero-center {
                text-align: center;
                padding: 1.5rem 1rem;
            }
            .hero-title {
                font-size: 2.2rem;
                font-weight: 800;
                color: #f3f7ff;
                margin: 0;
                letter-spacing: 0.3px;
            }
            .hero-subtitle {
                margin-top: 0.45rem;
                color: #b8c8ef;
                font-size: 1rem;
            }
            .rec-card {
                background: linear-gradient(160deg, #16213a 0%, #1e2f55 100%);
                border: 1px solid #35508f;
                border-radius: 14px;
                padding: 0.9rem 1rem;
                margin-bottom: 0.8rem;
                min-height: 165px;
            }
            .rec-title {
                color: #d8e6ff;
                font-size: 1rem;
                font-weight: 700;
                margin-bottom: 0.3rem;
            }
            .rec-body {
                color: #b7cbff;
                font-size: 0.9rem;
            }
            .stButton > button, .stFormSubmitButton > button {
                border-radius: 10px !important;
                border: 1px solid #3f64bb !important;
                background: linear-gradient(135deg, #2d6df8 0%, #2260db 100%) !important;
                color: #ffffff !important;
                font-weight: 700 !important;
                transition: transform 0.15s ease, box-shadow 0.15s ease;
            }
            .stButton > button:hover, .stFormSubmitButton > button:hover {
                transform: translateY(-1px);
                box-shadow: 0 8px 18px rgba(45,109,248,0.35);
            }
            div[data-testid="stMetric"] {
                background: #15203a;
                border: 1px solid #3d5ea7;
                border-radius: 12px;
                padding: 0.65rem 0.8rem;
            }
            div[data-testid="stMetric"] label,
            div[data-testid="stMetric"] p {
                color: #c8dcff !important;
            }
            div[data-testid="stMetricValue"] {
                color: #ffffff !important;
                font-weight: 800 !important;
            }
            .budget-pill {
                background: linear-gradient(140deg, #0f5132 0%, #1c7a52 100%);
                border: 1px solid #58c792;
                border-radius: 12px;
                color: #ecfff5;
                padding: 0.8rem 1rem;
                margin-top: 0.5rem;
                font-weight: 700;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_day_cards(days: List[Dict[str, Any]]) -> None:
    """Fallback vertical day-by-day renderer using INR formatting."""
    if not days:
        st.warning("No day-wise plan generated.")
        return
    for item in days:
        day = item.get("day", "?")
        place = item.get("place", "Destination")
        accommodation = item.get("accommodation", "Central stay")
        morning_activity = item.get("morning_activity", "Morning sightseeing")
        afternoon_activity = item.get("afternoon_activity", "Afternoon exploration")
        evening_activity = item.get("evening_activity", "Evening dinner and walk")
        breakdown = item.get("estimated_cost_breakdown") or {}
        day_cost = parse_inr_number(item.get("estimated_total_day_cost"), 0.0)
        stay_cost = parse_inr_number(breakdown.get("stay"), 0.0)
        move_food_cost = parse_inr_number(breakdown.get("food_local_transport"), 0.0)
        act_cost = parse_inr_number(breakdown.get("activities"), 0.0)
        with st.container(border=True):
            st.subheader(f"Day {day}")
            st.write(f"**Place:** {place}")
            st.write(f"**Accommodation:** {accommodation}")
            st.write(f"**Morning:** {morning_activity}")
            st.write(f"**Afternoon:** {afternoon_activity}")
            st.write(f"**Evening:** {evening_activity}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Stay (₹)", f"₹{stay_cost:,.0f}")
            c2.metric("Food+Transport (₹)", f"₹{move_food_cost:,.0f}")
            c3.metric("Activities (₹)", f"₹{act_cost:,.0f}")
            c4.metric("Day Total (₹)", f"₹{day_cost:,.0f}")


def _init_session_defaults() -> None:
    defaults = {
        "origin_input": "Pune, India",
        "destination_input": "Kyoto, Japan",
        "duration_input": 3,
        "budget_input": 150000,
        "interests_input": ["Food", "History"],
        "profile_input": "Solo",
        "pace_input": "Moderate",
        "top_k_input": 4,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def main() -> None:
    st.set_page_config(
        page_title="AI Travel Architect",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_dark_css()
    _init_session_defaults()

    st.markdown(
        """
        <div class="hero hero-center">
            <h1 class="hero-title">AI Travel Architect 🌍</h1>
            <p class="hero-subtitle">Real-time, guardrail-protected agentic itineraries built for you.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    provider_status = get_provider_status()

    with st.sidebar:
        st.markdown("### ⚙️ Trip Parameters")
        provider = st.selectbox(
            "LLM / Planning Provider",
            list(ALL_PROVIDERS),
            index=0,
        )
        active_labels = []
        if provider_status["anthropic"]:
            active_labels.append("Anthropic")
        if provider_status["openai"]:
            active_labels.append("OpenAI")
        if provider_status["gemini"]:
            active_labels.append("Gemini")
        if provider_status["groq"]:
            active_labels.append("Groq")
        if provider_status["tavily"]:
            active_labels.append("Tavily")
        active_labels.append("Wikivoyage + Web RAG")
        st.caption(f"Configured backends: {', '.join(active_labels)}")

        st.divider()
        st.markdown("#### 📍 The Basics")
        current_location = st.text_input(
            "Current Location (Trip Starts From)",
            key="origin_input",
            placeholder="e.g., Pune, India",
        )
        destination = st.text_input(
            "Destination",
            key="destination_input",
            placeholder="e.g., Kyoto, Japan",
        )
        bcol1, bcol2 = st.columns(2)
        with bcol1:
            duration_days = st.number_input(
                "Duration (Days)",
                min_value=1,
                max_value=21,
                step=1,
                key="duration_input",
            )
        with bcol2:
            budget_target_inr = st.number_input(
                "Budget Target (₹ INR)",
                min_value=5000,
                max_value=5000000,
                step=5000,
                key="budget_input",
                help="Soft target: planner keeps estimates realistic and near this value.",
            )
        st.divider()
        st.markdown("#### 🎒 Vibe & Preferences")
        interests = st.multiselect(
            "Interests",
            list(VALID_INTERESTS),
            key="interests_input",
        )
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            traveler_profile = st.selectbox(
                "Traveler Profile", list(VALID_PROFILES), key="profile_input"
            )
        with pcol2:
            travel_pace = st.selectbox(
                "Travel Pace", list(VALID_PACES), key="pace_input"
            )
        top_k = st.selectbox("Context Depth (top_k)", options=[2, 3, 4, 5, 6], key="top_k_input")

    st.subheader("Recommended Trips")
    recommendations = get_recommended_trips(current_location)
    r1, r2, r3 = st.columns(3)
    for i, (col, rec) in enumerate(zip([r1, r2, r3], recommendations), start=1):
        with col:
            # Escape all text interpolated into HTML to prevent injection.
            safe_title = html.escape(str(rec["title"]))
            safe_dest = html.escape(str(rec["destination"]))
            safe_desc = html.escape(str(rec["description"]))
            safe_focus = html.escape(", ".join(rec["interests"]))
            st.markdown(
                f"""
                <div class="rec-card">
                    <div class="rec-title">{safe_title}</div>
                    <div class="rec-body">
                        <b>Destination:</b> {safe_dest}<br>
                        <b>Duration:</b> {int(rec["duration_days"])} days<br>
                        <b>Indicative Cost:</b> ₹{int(rec["budget"]):,}<br>
                        <b>Focus:</b> {safe_focus}<br><br>
                        {safe_desc}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Plan This Trip", key=f"plan_rec_{i}", use_container_width=True):
                st.session_state["destination_input"] = rec["destination"]
                st.session_state["duration_input"] = int(rec["duration_days"])
                st.session_state["budget_input"] = int(rec["budget"])
                st.session_state["interests_input"] = list(rec["interests"])
                st.rerun()

    with st.form("generate_itinerary_form", clear_on_submit=False):
        generate_clicked = st.form_submit_button("Generate Live Itinerary", use_container_width=True)

    if generate_clicked:
        with st.status("Running Agentic Web RAG & Guardrails pipeline...", expanded=True) as status:
            try:
                status.write("🛡️ Guardrail Agent validating & sanitizing trip parameters...")
                status.write("🔍 Research & Weather Agents gathering live destination intelligence...")
                status.write("🧠 Synthesis & Verification Agents building your clustered itinerary...")
                result = generate_travel_plan(
                    origin=current_location,
                    destination=destination,
                    duration_days=int(duration_days),
                    budget_target_inr=float(budget_target_inr),
                    interests=list(interests),
                    traveler_profile=traveler_profile,
                    travel_pace=travel_pace,
                    top_k=int(top_k),
                    provider=provider,
                )
                status.update(
                    label=f"Itinerary generated via {result['provider_used']}.",
                    state="complete",
                )
            except ValueError as val_err:
                status.update(label="Blocked by input guardrail.", state="error")
                st.error(str(val_err))
                return
            except Exception as exc:
                status.update(label="Generation failed.", state="error")
                st.error(f"Unexpected error while generating itinerary: {exc}")
                return

        itinerary = result["itinerary"]
        weather_summary = result["weather_summary"]
        itinerary_days = itinerary.get("days", [])
        est_total = parse_inr_number(itinerary.get("estimated_total_cost"), 0.0)

        st.subheader("Current Conditions")
        st.write(itinerary.get("current_conditions_summary", weather_summary))

        st.subheader("Trip Overview")
        st.info(
            f"From **{result['request']['origin']}** to **{result['request']['destination']}** "
            f"• Engine: **{result['provider_used']}**"
        )

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Estimated Budget (INR)", f"₹{est_total:,.0f}")
        metric_col2.metric("Planned Days", str(len(itinerary_days)))
        metric_col3.metric("Travel Pace", result["request"]["travel_pace"])

        st.subheader("Day-by-Day Plan")
        if itinerary_days:
            tabs = st.tabs([f"Day {d.get('day', idx + 1)}" for idx, d in enumerate(itinerary_days)])
            for i, tab in enumerate(tabs):
                with tab:
                    item = itinerary_days[i]
                    st.markdown(f"### {item.get('place', destination)}")
                    st.write(f"**Zone/Cluster:** {item.get('zone', 'Central District')}")
                    st.write(f"**Accommodation:** {item.get('accommodation', 'Central Stay')}")

                    with st.container(border=True):
                        col1, col2 = st.columns([1, 4])
                        col1.write("**09:00 AM**")
                        col2.write(f"🏛️ **{item.get('morning_activity', '')}**")
                        col2.caption(item.get("morning_description", ""))

                    with st.container(border=True):
                        col1, col2 = st.columns([1, 4])
                        col1.write("**12:30 PM**")
                        col2.write(f"🍲 **{item.get('lunch', '')}**")
                        col2.caption("Lunch near morning activity for minimal transit.")

                    with st.container(border=True):
                        col1, col2 = st.columns([1, 4])
                        col1.write("**02:00 PM**")
                        col2.write(f"🧭 **{item.get('afternoon_activity', '')}**")
                        col2.caption("Afternoon activity in the same geographic cluster.")

                    with st.container(border=True):
                        col1, col2 = st.columns([1, 4])
                        col1.write("**05:00 PM**")
                        col2.write("☕ **Downtime / Buffer**")
                        col2.caption(item.get("buffer_plan", ""))

                    with st.container(border=True):
                        col1, col2 = st.columns([1, 4])
                        col1.write("**07:00 PM**")
                        col2.write(f"🌆 **{item.get('evening_activity', '')}**")
                        col2.caption("Evening plan with dinner and local experience.")

                    transit = item.get("transit_times") or {}
                    st.caption(
                        "Transit estimates — "
                        f"Stay→Morning: {transit.get('accommodation_to_morning', 'N/A')}, "
                        f"Morning→Lunch: {transit.get('morning_to_lunch', 'N/A')}, "
                        f"Lunch→Afternoon: {transit.get('lunch_to_afternoon', 'N/A')}, "
                        f"Afternoon→Evening: {transit.get('afternoon_to_evening', 'N/A')}"
                    )

                    breakdown = item.get("estimated_cost_breakdown") or {}
                    stay_v = parse_inr_number(breakdown.get("stay"), 0.0)
                    ft_v = parse_inr_number(breakdown.get("food_local_transport"), 0.0)
                    act_v = parse_inr_number(breakdown.get("activities"), 0.0)
                    day_v = parse_inr_number(item.get("estimated_total_day_cost"), 0.0)

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Stay (₹)", f"₹{stay_v:,.0f}")
                    c2.metric("Food+Transport (₹)", f"₹{ft_v:,.0f}")
                    c3.metric("Activities (₹)", f"₹{act_v:,.0f}")
                    c4.metric("Day Total (₹)", f"₹{day_v:,.0f}")

                    st.info(f"💡 Pro-Tip: {item.get('pro_tip', '')}")
        else:
            render_day_cards(itinerary_days)

        st.subheader("Budget Tracker")
        target = float(result["request"]["budget_target_inr"])
        delta = target - est_total
        st.metric(
            "Estimated vs Target (INR)",
            f"₹{est_total:,.0f}",
            f"₹{abs(delta):,.0f} {'under target' if delta >= 0 else 'over target'}",
        )
        st.markdown(
            f"""
            <div class="budget-pill">
                Budget Summary: Estimated spend ₹{est_total:,.0f} vs target ₹{target:,.0f}.
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Agent Workflow & Guardrail Audit"):
            for step in result["agents_trace"]:
                st.write(f"**{step['agent']}** ({step['status']}): {step['detail']}")
            if result["rag"]["sources"]:
                st.markdown("**Live Sources Referenced:**")
                for src in result["rag"]["sources"][:5]:
                    st.write(f"- [{src.get('title', 'Source')}]({src.get('url', '')})")


if __name__ == "__main__":
    main()
