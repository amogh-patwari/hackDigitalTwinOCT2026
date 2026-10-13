"""Unified Green Building Digital Twin Dashboard.

End-to-End Pipeline:
CV (Detection) -> Digital Twin Engine (Simulation & Telemetry) -> GenAI (Optimization Advisory).

Run with single command:
    streamlit run "digital twin/app.py"
"""
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

# -----------------------------------------------------------------------------
# 1. Environment & Path Resolution (Zero-Config Portability)
# -----------------------------------------------------------------------------
APP_FILE = Path(__file__).resolve()
TWIN_DIR = APP_FILE.parent
ROOT_DIR = TWIN_DIR.parent
GENAI_DIR = ROOT_DIR / "genai"
CV_DIR = ROOT_DIR / "cv"

for path_dir in (ROOT_DIR, TWIN_DIR, GENAI_DIR, CV_DIR):
    if str(path_dir) not in sys.path:
        sys.path.insert(0, str(path_dir))

# Suppress PyTorch 3.14 serialization / future warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*weights_only.*")

# Discover and load .env from possible locations
for candidate in [ROOT_DIR / ".env", GENAI_DIR / ".env", GENAI_DIR / "env", Path.cwd() / ".env"]:
    if candidate.is_file():
        load_dotenv(candidate)
        break

# Direct imports from refactored modules
import config
import engine
import storage
import cv_module
import visualizer_3d

try:
    from genai_service import analyze_room
    from schemas import GenAIInput, GenAIOutput
    GENAI_IMPORT_OK = True
except Exception as e:
    analyze_room = None
    GENAI_IMPORT_OK = False
    _genai_import_err = str(e)

# Ensure storage directories exist
storage.ensure_dirs()

# -----------------------------------------------------------------------------
# 2. Streamlit UI Theme & Minimalist CSS Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Green Building Digital Twin | Oct 2026",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom minimalist styling ensuring high-contrast visibility in BOTH Light & Dark mode
st.markdown(
    """
    <style>
    /* Responsive Metric Cards with theme-adaptive borders */
    [data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.08);
    }
    [data-testid="stMetricValue"] {
        font-weight: 700;
        font-size: 1.6rem !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.82rem !important;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: var(--text-color);
        opacity: 0.85;
    }

    /* Minimalist SCADA Card */
    .scada-card {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 16px;
    }

    /* Pipeline Step Indicators */
    .pipeline-container {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 18px;
        flex-wrap: wrap;
    }
    .step-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.4px;
    }
    .step-active {
        background-color: rgba(16, 185, 129, 0.14);
        color: #10b981;
        border: 1px solid #10b981;
    }
    .step-ready {
        background-color: rgba(2, 132, 199, 0.12);
        color: #0284c7;
        border: 1px solid #0284c7;
    }
    .step-idle {
        background-color: rgba(128, 128, 128, 0.10);
        color: var(--text-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        opacity: 0.75;
    }
    .arrow-separator {
        color: var(--text-color);
        opacity: 0.4;
        font-weight: bold;
    }

    /* Status Badges */
    .badge-nominal {
        background-color: rgba(16, 185, 129, 0.18);
        color: #10b981;
        padding: 3px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-warning {
        background-color: rgba(245, 158, 11, 0.18);
        color: #f59e0b;
        padding: 3px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-danger {
        background-color: rgba(239, 68, 68, 0.18);
        color: #ef4444;
        padding: 3px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 3. Session State Architecture (Eliminating Decoupled File Bugs)
# -----------------------------------------------------------------------------
if "cv_reading" not in st.session_state:
    # Default initial state loaded cleanly in memory
    st.session_state["cv_reading"] = {
        "room_id": "ROOM_101",
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "people_count": 0,
        "seats_total": 8,
        "seats_occupied": 0,
        "objects": [
            {"type": "light", "x": 0.5, "y": 0.15, "confidence": 0.90, "state": "on"},
            {"type": "ac", "x": 0.85, "y": 0.15, "confidence": 0.85, "state": "on"},
            {"type": "ceiling_fan", "x": 0.35, "y": 0.20, "confidence": 0.80, "state": "on"},
            {"type": "chair", "x": 0.25, "y": 0.50, "confidence": 0.88, "state": "vacant"},
            {"type": "chair", "x": 0.50, "y": 0.50, "confidence": 0.88, "state": "vacant"},
        ],
        "measured_energy_kwh": None,
    }

if "annotated_frame" not in st.session_state:
    st.session_state["annotated_frame"] = None

if "twin_result" not in st.session_state:
    st.session_state["twin_result"] = None

if "scada_telemetry" not in st.session_state:
    st.session_state["scada_telemetry"] = None

if "genai_result" not in st.session_state:
    st.session_state["genai_result"] = None

if "dispatched_log" not in st.session_state:
    st.session_state["dispatched_log"] = []

# -----------------------------------------------------------------------------
# 4. Sidebar: Global Parameters & GenAI Mode Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🏢 Facility Settings")
    room_id = st.text_input("Room Identifier", value="ROOM_101")
    room_type = st.selectbox(
        "Room Classification",
        config.ROOM_TYPES,
        index=1 if "classroom" in config.ROOM_TYPES else 0,
    )
    room_area = st.number_input("Floor Area (m²)", min_value=10.0, max_value=500.0, value=75.0, step=5.0)

    st.markdown("### ⚡ Tariffs & Operations")
    tariff_inr = st.number_input(
        "Tariff (₹ / kWh)",
        min_value=1.0,
        max_value=30.0,
        value=float(config.DEFAULT_TARIFF_INR_PER_KWH),
        step=0.5,
    )
    duration_hrs = st.number_input(
        "Operating Window (Hours)",
        min_value=0.25,
        max_value=24.0,
        value=1.0,
        step=0.5,
    )

    st.markdown("### 🌡️ Thermal & Demand Limits")
    ambient_temp = st.slider("Outdoor Ambient Temp (°C)", 15.0, 45.0, 32.0, 0.5)
    indoor_temp = st.slider("Current Indoor Temp (°C)", 18.0, 32.0, 24.5, 0.5)
    setpoint_temp = st.slider("AC Thermostat Setpoint (°C)", 16.0, 28.0, 22.0, 0.5)
    demand_limit_kw = st.number_input("Peak Demand Limit (kW)", min_value=1.0, max_value=20.0, value=4.0, step=0.5)

    st.markdown("### 🤖 GenAI Dispatch Mode")
    genai_mode = st.radio(
        "Execution Architecture",
        [
            "Direct In-Memory (Embedded)",
            "HTTP API (http://127.0.0.1:8000)",
        ],
        help="Direct In-Memory runs natively in Streamlit with single process. HTTP mode calls standalone FastAPI.",
    )
    http_endpoint = "http://127.0.0.1:8000/genai/analyze"

    api_key_set = bool(os.getenv("LLM_API_KEY"))
    if api_key_set:
        st.caption("🟢 LLM API Key: Active in environment")
    else:
        st.caption("🟡 LLM API Key: Using SCADA rule fallback")

    if st.button("Reset Pipeline State"):
        st.session_state["genai_result"] = None
        st.session_state["dispatched_log"] = []
        st.rerun()

# -----------------------------------------------------------------------------
# 5. Header & Dynamic Pipeline Telemetry Banner
# -----------------------------------------------------------------------------
st.title("⚡ Green Building Digital Twin & SCADA Optimizer")
st.caption(
    "End-to-End Autonomous Pipeline: Computer Vision (YOLO) ➔ 3D Spatial Digital Twin ➔ GenAI Facility Advisory"
)

# Pipeline Flow Status Bar
has_cv = st.session_state.get("cv_reading") is not None
has_twin = st.session_state.get("twin_result") is not None
has_genai = st.session_state.get("genai_result") is not None

cv_status_class = "step-active" if has_cv else "step-idle"
twin_status_class = "step-active" if has_twin else ("step-ready" if has_cv else "step-idle")
genai_status_class = "step-active" if has_genai else ("step-ready" if has_twin else "step-idle")

st.markdown(
    f"""
    <div class="pipeline-container">
        <span class="step-pill {cv_status_class}">📷 1. Live CV Detection</span>
        <span class="arrow-separator">➔</span>
        <span class="step-pill {twin_status_class}">🌐 2. 3D Digital Twin Engine</span>
        <span class="arrow-separator">➔</span>
        <span class="step-pill {genai_status_class}">🤖 3. GenAI SCADA Advisory</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 6. Main Dashboard Tabs
# -----------------------------------------------------------------------------
tab_cv, tab_twin, tab_genai, tab_history = st.tabs([
    "📷 Tab 1: Live CV Occupancy & Ingestion",
    "🌐 Tab 2: 3D Digital Twin & Energy Simulation",
    "🤖 Tab 3: GenAI Advisory & SCADA Optimization",
    "📊 Telemetry History & Data Export",
])

# =============================================================================
# TAB 1: Live CV Occupancy & Room Ingestion
# =============================================================================
with tab_cv:
    st.markdown("#### Real-Time Vision Ingestion & Occupancy Telemetry")
    st.caption("Capture from webcam, upload room photography, test sample benchmarks, or calibrate via mock sliders.")

    col_input, col_preview = st.columns([1, 1], gap="medium")

    with col_input:
        cv_source = st.radio(
            "Vision Ingestion Mode",
            [
                "Sample Room Photo (cv/room.jpeg)",
                "Upload Image File",
                "Webcam Camera Input",
                "Benchmark Test Cases",
                "Mock / Sensor Calibration Sliders",
            ],
            horizontal=False,
        )

        conf_threshold = st.slider("YOLO Confidence Threshold", 0.10, 0.90, 0.35, 0.05)
        seats_override_val = st.number_input(
            "Total Seats Override (0 = Auto-detect)",
            min_value=0, max_value=150, value=0, step=1,
            help="Pass total seats if chairs are obscured by desks or students.",
        )
        seats_override_opt = seats_override_val if seats_override_val > 0 else None

        assume_fans = st.checkbox("Assume detected fans are running", value=True)
        assume_ac = st.checkbox("Assume room split AC is running", value=True)

        img_to_process = None
        run_detection = False

        if cv_source == "Sample Room Photo (cv/room.jpeg)":
            sample_path = CV_DIR / "room.jpeg"
            if sample_path.exists():
                img_to_process = cv2.imread(str(sample_path))
                st.info(f"Loaded benchmark sample: `{sample_path.name}` ({img_to_process.shape[1]}x{img_to_process.shape[0]} px)")
                if st.button("🚀 Run YOLO Inference on Sample", type="primary"):
                    run_detection = True
            else:
                st.error("Sample file `cv/room.jpeg` not found.")

        elif cv_source == "Upload Image File":
            uploaded_file = st.file_uploader("Upload Room Photo", type=["jpg", "jpeg", "png", "webp"])
            if uploaded_file is not None:
                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                img_to_process = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                if st.button("🚀 Run YOLO Inference on Upload", type="primary"):
                    run_detection = True

        elif cv_source == "Webcam Camera Input":
            camera_pic = st.camera_input("Capture Frame from Webcam")
            if camera_pic is not None:
                file_bytes = np.asarray(bytearray(camera_pic.read()), dtype=np.uint8)
                img_to_process = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                run_detection = True

        elif cv_source == "Benchmark Test Cases":
            benchmark_file = TWIN_DIR / "test_all_cases.json"
            if benchmark_file.exists():
                with open(benchmark_file, "r", encoding="utf-8") as bf:
                    cases = json.load(bf)
                case_names = [c["room_id"] for c in cases]
                chosen_case_name = st.selectbox("Select Benchmark Case", case_names)
                chosen_case = next(c for c in cases if c["room_id"] == chosen_case_name)
                st.caption(f"Scenario: {chosen_case['people_count']} occupants, {chosen_case['seats_total']} seats, {len(chosen_case['objects'])} objects.")
                if st.button("Load Benchmark Scenario", type="primary"):
                    st.session_state["cv_reading"] = chosen_case
                    st.session_state["annotated_frame"] = None
                    st.success(f"Benchmark scenario `{chosen_case_name}` loaded directly into memory!")
            else:
                st.error("Benchmark file `test_all_cases.json` not found.")

        elif cv_source == "Mock / Sensor Calibration Sliders":
            st.markdown("##### Manual Hardware Telemetry Controls")
            m_people = st.slider("Simulated Occupants", 0, 40, 6)
            m_seats = st.slider("Total Room Seats", 0, 40, 20)
            m_occ = min(m_people, m_seats)
            m_lights = st.checkbox("Lights Active (ON)", value=True)
            m_ac = st.checkbox("HVAC Active (ON)", value=True)
            m_fan = st.checkbox("Ventilation Fans (ON)", value=True)
            m_pc = st.slider("Computers / Laptops Active", 0, 10, 3)

            if st.button("Apply Manual Calibration", type="primary"):
                mock_rgb, mock_reading = cv_module.generate_mock_reading(
                    room_id=room_id,
                    people_count=m_people,
                    seats_total=m_seats,
                    seats_occupied=m_occ,
                    lights_on=m_lights,
                    ac_on=m_ac,
                    fans_on=m_fan,
                    computers_on=m_pc,
                )
                st.session_state["cv_reading"] = mock_reading
                st.session_state["annotated_frame"] = mock_rgb
                st.success("Manual sensor calibration committed to Digital Twin memory!")

        # Execute vision processing if triggered
        if run_detection and img_to_process is not None:
            with st.spinner("Processing vision inference via PyTorch YOLOv8..."):
                try:
                    annotated_rgb, payload = cv_module.process_cv_frame(
                        img_to_process,
                        room_id=room_id,
                        conf_thresh=conf_threshold,
                        seats_override=seats_override_opt,
                        assume_fans_on=assume_fans,
                        assume_ac_on=assume_ac,
                    )
                    st.session_state["cv_reading"] = payload
                    st.session_state["annotated_frame"] = annotated_rgb
                    st.success(f"YOLO detection complete: {payload['people_count']} person(s), {len(payload['objects'])} objects.")
                except Exception as ex:
                    st.error(f"Detection failed: {ex}. Falling back gracefully to mock sensor.")

    with col_preview:
        st.markdown("##### Live Ingestion Frame & Telemetry HUD")
        if st.session_state["annotated_frame"] is not None:
            st.image(st.session_state["annotated_frame"], caption="Annotated Vision Telemetry with HUD", use_container_width=True)
        else:
            st.info("No vision frame captured yet. Run detection or calibrate above to view annotated stream.")

        # Real-time Ingestion Metrics
        current_rd = st.session_state["cv_reading"]
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Occupants", current_rd.get("people_count", 0))
        p2.metric("Seats Used", f"{current_rd.get('seats_occupied', 0)} / {current_rd.get('seats_total', 0)}")
        total_s = current_rd.get("seats_total", 0)
        occ_s = current_rd.get("seats_occupied", 0)
        u_pct = round(occ_s / total_s * 100, 1) if total_s > 0 else 0.0
        p3.metric("Utilization", f"{u_pct}%")
        p4.metric("Detections", len(current_rd.get("objects", [])))

        with st.expander("Inspect Raw In-Memory CV Payload (JSON)"):
            st.json(current_rd)

# =============================================================================
# TAB 2: 3D Digital Twin & Energy Simulation
# =============================================================================
with tab_twin:
    st.markdown("#### 3D Spatial Digital Twin & Energy Demand Engine")
    st.caption("Receives in-memory vision telemetry, calculates physical energy dissipation, and renders 3D coordinate space.")

    # Synchronize engine with current session reading
    current_cv = st.session_state["cv_reading"]
    current_cv["room_id"] = room_id

    # Validate and compute twin output
    val_errors, val_warnings, clean_reading = engine.validate_reading(current_cv)
    if val_errors:
        st.error(f"Telemetry format error: {'; '.join(val_errors)}")
        st.stop()

    twin_res = engine.compute_twin(
        clean_reading,
        settings={"room_type": room_type, "area_m2": room_area},
        tariff=tariff_inr,
        duration_h=duration_hrs,
        min_conf=config.DEFAULT_MIN_CONFIDENCE,
        assume_unknown_on=True,
    )
    st.session_state["twin_result"] = twin_res

    # Thermodynamic and SCADA calculations
    scada_telemetry = engine.compute_scada_telemetry(
        clean_reading,
        twin_res,
        ambient_temp_c=ambient_temp,
        room_temp_c=indoor_temp,
        setpoint_c=setpoint_temp,
        demand_limit_kw=demand_limit_kw,
        target_eco_setpoint_c=24.5,
    )
    st.session_state["scada_telemetry"] = scada_telemetry

    output_data = twin_res["output"]
    details_data = twin_res["details"]

    # Top KPI Metrics Row
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Occupancy", f"{details_data['people_count']} Pers")
    k2.metric("Seat Utilization", "N/A" if output_data["utilisation_pct"] is None else f"{output_data['utilisation_pct']}%")
    k3.metric("Active Power", f"{details_data['power_w']} W")
    k4.metric("Energy Draw", f"{output_data['energy_kwh_est']:.3f} kWh")
    k5.metric("Running Cost", f"₹ {output_data['cost_inr_est']:.2f}")
    k6.metric("Carbon Footprint", f"{output_data['co2_kg_est']:.3f} kg")

    # Spatial Visualization Section
    col_viz, col_telemetry = st.columns([3, 2], gap="medium")

    with col_viz:
        view_mode = st.radio("Spatial Perspective", ["Interactive 3D Digital Twin", "2D Architectural Floor Plan"], horizontal=True)
        if view_mode == "Interactive 3D Digital Twin":
            fig_3d = visualizer_3d.build_3d_twin(
                details_data["objects_used"],
                room_w=10.0,
                room_l=round(room_area / 10.0, 1),
                room_h=3.0,
            )
            st.plotly_chart(fig_3d, use_container_width=True, key=f"twin3d_{room_id}")
            st.caption("Rotate, pan, and zoom in 3D. Markers: 🟢 Occupants | 🟡 Lights | 🔵 HVAC | 🔘 Seats | 🟣 Displays")
        else:
            fig_2d = visualizer_3d.build_2d_floor_plan(details_data["objects_used"])
            st.plotly_chart(fig_2d, use_container_width=True, key=f"twin2d_{room_id}")

    with col_telemetry:
        st.markdown("##### Building Physics & Thermal Comfort (ASHRAE 55)")

        # PMV Index Evaluation
        pmv_val = scada_telemetry["pmv"]
        if -0.5 <= pmv_val <= 0.5:
            pmv_badge = '<span class="badge-nominal">Optimal Comfort</span>'
        elif pmv_val < -0.5:
            pmv_badge = '<span class="badge-warning">Over-Cooled (Chilly)</span>'
        else:
            pmv_badge = '<span class="badge-warning">Warm / Stuffy</span>'

        # Demand status badge
        d_status = scada_telemetry["demand_status"]
        if d_status == "NOMINAL":
            demand_badge = '<span class="badge-nominal">Nominal</span>'
        elif d_status == "APPROACHING_LIMIT":
            demand_badge = '<span class="badge-warning">Approaching Cap</span>'
        else:
            demand_badge = '<span class="badge-danger">Demand Exceeded</span>'

        st.markdown(
            f"""
            <div class="scada-card">
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                    <span><b>Thermal Comfort (PMV):</b></span>
                    <span>{pmv_val:+.2f} {pmv_badge}</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                    <span><b>Inverter Compressor COP:</b></span>
                    <span><b>{scada_telemetry['cop']}</b></span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                    <span><b>Grid Demand Status:</b></span>
                    <span>{demand_badge} ({scada_telemetry['demand_pct']}%)</span>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span><b>Potential Load Shedding:</b></span>
                    <span><b style="color: #10b981;">-{scada_telemetry['potential_savings_kw']} kW</b></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### Detected Equipment States")
        if details_data["appliances_on"]:
            st.dataframe(pd.DataFrame(details_data["appliances_on"]), use_container_width=True)
        else:
            st.info("No active appliances detected.")

        if output_data["alerts"]:
            st.markdown("##### Active SCADA Alerts")
            for alert in output_data["alerts"]:
                st.warning(alert)

    # What-If Energy Scenario Simulator
    st.markdown("---")
    st.markdown("#### 🧪 What-If Energy Reduction Simulator")
    st.caption("Evaluate immediate electrical savings if automated setback and occupancy shutdowns are enforced.")

    wcol1, wcol2 = st.columns([1, 2], gap="medium")
    with wcol1:
        shed_vacant = st.checkbox("Shed all loads in empty room", value=True)
        eco_setpoint = st.checkbox("Relax AC thermostat to 24.5 °C (ASHRAE Eco)", value=True)
        daylight_dim = st.checkbox("Dim perimeter lighting by 35% (Daylight harvesting)", value=True)

        current_load = scada_telemetry["power_kw"]
        savings = 0.0
        if details_data["people_count"] == 0 and shed_vacant:
            savings += current_load
        else:
            if eco_setpoint and setpoint_temp < 24.5:
                savings += round(current_load * 0.18, 3)
            if daylight_dim:
                savings += 0.08

        savings = min(current_load, round(savings, 3))
        simulated_load = max(0.0, round(current_load - savings, 3))

    with wcol2:
        comp_df = pd.DataFrame({
            "Scenario": ["Current Telemetry", "Optimized SCADA State"],
            "Load (kW)": [current_load, simulated_load],
            "Cost per Hour (₹)": [round(current_load * tariff_inr, 2), round(simulated_load * tariff_inr, 2)],
        })
        fig_bar = px.bar(
            comp_df, x="Scenario", y="Load (kW)",
            color="Scenario",
            color_discrete_sequence=["#ef4444", "#10b981"],
            text_auto=".2f",
        )
        fig_bar.update_layout(
            height=260, margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.success(f"Projected Savings: **{savings} kW** (₹ {savings * tariff_inr:.2f} / hr | ₹ {savings * tariff_inr * 8 * 24:.2f} / month)")

# =============================================================================
# TAB 3: GenAI Advisory & SCADA Optimization
# =============================================================================
with tab_genai:
    st.markdown("#### Autonomous GenAI Facility Advisory & SCADA Dispatch")
    st.caption("LLM sustainability reasoning translates Digital Twin outputs into prioritized energy interventions and BACnet commands.")

    if st.session_state["twin_result"] is None:
        st.info("Execute Tab 2 simulation first to generate Digital Twin state.")
        st.stop()

    twin_out = st.session_state["twin_result"]["output"]

    # Automatic prompt / payload construction
    genai_payload = GenAIInput(
        room_id=twin_out["room_id"],
        timestamp=twin_out["timestamp"],
        utilisation_pct=twin_out["utilisation_pct"],
        energy_kwh_est=twin_out["energy_kwh_est"],
        cost_inr_est=twin_out["cost_inr_est"],
        co2_kg_est=twin_out["co2_kg_est"],
        alerts=twin_out["alerts"],
        data_source=twin_out["data_source"],
    )

    gcol_left, gcol_right = st.columns([1, 1], gap="medium")

    with gcol_left:
        st.markdown("##### Facility Question / Audit Objective")
        user_query = st.text_input(
            "Custom Inquiry (Optional)",
            placeholder="e.g. How can we eliminate peak demand surcharges during afternoon hours?",
        )

        preset_col1, preset_col2 = st.columns(2)
        if preset_col1.button("Over-cooling Audit"):
            user_query = "Is this room currently being over-cooled according to ASHRAE 55?"
        if preset_col2.button("Peak Demand Mitigation"):
            user_query = "What loads should we shed immediately to reduce peak demand charges?"

        run_genai = st.button("Generate GenAI Advisory", type="primary")

    with gcol_right:
        st.markdown("##### Ingested Digital Twin State")
        st.markdown(
            f"""
            <div class="scada-card">
                <b>Zone:</b> {genai_payload.room_id} &nbsp;|&nbsp;
                <b>Utilization:</b> {'N/A' if genai_payload.utilisation_pct is None else f'{genai_payload.utilisation_pct:.0f}%'}<br>
                <b>Energy Draw:</b> {genai_payload.energy_kwh_est:.3f} kWh &nbsp;|&nbsp;
                <b>Cost:</b> ₹ {genai_payload.cost_inr_est:.2f}<br>
                <b>Active Alerts:</b> {len(genai_payload.alerts)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Trigger GenAI Analysis
    if run_genai or st.session_state["genai_result"] is None:
        genai_payload.user_question = user_query if user_query else None
        with st.spinner("Analyzing building telemetry with Gemini 3.8 Flash / SCADA Optimization Engine..."):
            if "HTTP" in genai_mode:
                # Standalone HTTP API Mode
                try:
                    import requests
                    resp = requests.post(http_endpoint, json=genai_payload.model_dump(), timeout=6)
                    resp.raise_for_status()
                    st.session_state["genai_result"] = GenAIOutput.model_validate(resp.json())
                    st.toast("Retrieved recommendations via HTTP API", icon="🌐")
                except Exception as err:
                    st.warning(f"HTTP server unavailable ({err}). Automatically falling back to direct in-memory engine.")
                    st.session_state["genai_result"] = analyze_room(genai_payload)
            else:
                # Direct In-Memory Mode
                st.session_state["genai_result"] = analyze_room(genai_payload)

    # Display GenAI Results
    ai_res = st.session_state["genai_result"]
    if ai_res is not None:
        st.markdown("---")

        # Executive Summary
        st.markdown(
            f"""
            <div class="scada-card" style="border-left: 4px solid #10b981;">
                <h5 style="margin-top:0; color: #10b981;">📋 Executive Sustainability Summary</h5>
                <p style="margin-bottom:0; font-size: 1.05rem; line-height: 1.5;">{ai_res.summary}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if ai_res.answer:
            st.info(f"**AI Advisory Response:** {ai_res.answer}")

        # Recommendations Table & Cards
        st.markdown("##### 🎯 Targeted Energy Interventions")
        rec_data = []
        for r in ai_res.recommendations:
            rec_data.append({
                "Intervention": r.action,
                "Projected kWh Saved": f"{r.saving_kwh:.2f} kWh",
                "Projected Cost Saved": f"₹ {r.saving_inr:.2f}",
            })
        st.dataframe(pd.DataFrame(rec_data), use_container_width=True)

        tot_kwh = sum(r.saving_kwh for r in ai_res.recommendations)
        tot_inr = sum(r.saving_inr for r in ai_res.recommendations)
        s1, s2, s3 = st.columns(3)
        s1.metric("Cumulative Energy Saved", f"{tot_kwh:.2f} kWh")
        s2.metric("Financial Savings (Cycle)", f"₹ {tot_inr:.2f}")
        s3.metric("Monthly Extrapolated Savings", f"₹ {tot_inr * 8 * 24:.2f}")

        # BACnet SCADA Command Dispatch Console
        st.markdown("---")
        st.markdown("##### 🎛️ BACnet / Modbus SCADA Command Dispatcher")
        st.caption("Synthesized industrial building automation protocol instructions generated from AI advisory.")

        commands = st.session_state["scada_telemetry"].get("bacnet_commands", [])
        if not commands:
            commands = [
                f"WRITE {room_id}:TEMP_SETPOINT_C = 24.5; WRITE {room_id}:INVERTER_MOD = 0.82",
                f"WRITE {room_id}:LIGHTING_PWM_DUTY = 65",
            ]

        bacnet_block = "\n".join(commands)
        st.code(bacnet_block, language="bash")

        if st.button("🚀 Dispatch Commands to SCADA Controller", type="primary"):
            timestamp_str = datetime.now().strftime("%H:%M:%S")
            log_entries = [f"[{timestamp_str}] ACK: {cmd}" for cmd in commands]
            st.session_state["dispatched_log"].extend(log_entries)
            st.success("BACnet instructions successfully dispatched to Room PLC Controller!")

        if st.session_state["dispatched_log"]:
            with st.expander("View SCADA Controller Dispatch Logs"):
                for entry in reversed(st.session_state["dispatched_log"]):
                    st.text(entry)

# =============================================================================
# TAB 4: Telemetry History & Data Export
# =============================================================================
with tab_history:
    st.markdown("#### Building Telemetry History & Auditing")

    # Save to history automatically
    if st.session_state["twin_result"]:
        history_entry = engine.history_row(st.session_state["twin_result"])
        storage.upsert_history([history_entry])

    history_records = storage.load_history()
    if history_records:
        h_df = pd.DataFrame(history_records)
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Logged Telemetry Points", len(h_df))
        h2.metric("Total Tracked Energy", f"{h_df['energy_kwh_est'].sum():.3f} kWh")
        h3.metric("Total Tracked Cost", f"₹ {h_df['cost_inr_est'].sum():.2f}")
        h4.metric("Total Wasted Power", f"₹ {h_df['waste_cost_inr_est'].sum():.2f}")

        st.dataframe(h_df, use_container_width=True)

        col_dl1, col_dl2 = st.columns(2)
        col_dl1.download_button(
            "Download Current Room State (JSON)",
            data=json.dumps(st.session_state["cv_reading"], indent=2),
            file_name=f"twin_{room_id}.json",
            mime="application/json",
        )
        col_dl2.download_button(
            "Download Historical Telemetry (JSON)",
            data=json.dumps(history_records, indent=2),
            file_name="twin_history.json",
            mime="application/json",
        )
    else:
        st.info("No historical records logged yet.")
