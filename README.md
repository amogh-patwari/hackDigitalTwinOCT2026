# ⚡ Green Building Digital Twin & Autonomous SCADA Optimizer

[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit%201.50+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![YOLOv8](https://img.shields.io/badge/Vision-Ultralytics%20YOLOv8-00FFFF?logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/ML-PyTorch%202.6+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Plotly](https://img.shields.io/badge/3D%20Twin-Plotly%203D-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)
[![GenAI](https://img.shields.io/badge/AI%20Advisory-Gemini%203.8%20Flash-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)
[![Standards](https://img.shields.io/badge/Compliance-ASHRAE%2055%20%7C%20BACnet-10B981)](#)

A unified, closed-loop building intelligence platform that executes an end-to-end data pipeline under a **single unified Streamlit application**:

$$\mathbf{Computer\ Vision\ (Detection)} \;\longrightarrow\; \mathbf{3D\ Digital\ Twin\ (Physics\ \&\ Telemetry)} \;\longrightarrow\; \mathbf{GenAI\ (SCADA\ Optimization)}$$

---

## 📌 Table of Contents
1. [System Architecture](#-system-architecture)
2. [Quick Start & Launch](#-quick-start--launch)
3. [Dashboard Features & Pipeline Breakdown](#-dashboard-features--pipeline-breakdown)
   - [Tab 1: Live CV Occupancy & Ingestion](#tab-1-live-cv-occupancy--room-ingestion)
   - [Tab 2: 3D Digital Twin & Energy Simulation](#tab-2-3d-digital-twin--energy-simulation)
   - [Tab 3: GenAI Advisory & SCADA Optimization](#tab-3-genai-advisory--scada-optimization)
   - [Tab 4: Telemetry History & Export](#tab-4-telemetry-history--data-export)
4. [Refactoring & Architectural Fixes](#-refactoring--architectural-fixes)
5. [Project Structure](#-project-structure)
6. [Configuration & Environment Variables](#-configuration--environment-variables)
7. [Unit Testing & Verification](#-unit-testing--verification)

---

## 🏗️ System Architecture

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                 1. VISION INGESTION LAYER                              │
│   • Multi-Source: Live Webcam | Image Upload | Benchmark Sample | Calibration Sliders  │
│   • Ultralytics YOLOv8 Inference: Occupants, Seats/Chairs, Displays, Appliances        │
│   • Spatial IoU Person-to-Seat Matching: Real-Time Seat Utilization %                  │
│   • Adaptive Scene Luminosity Sensing: Luminaire Ambient Contrast (ON / OFF)           │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │ Direct In-Memory Function / st.session_state
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        2. 3D DIGITAL TWIN & SIMULATION ENGINE                          │
│   • Interactive 3D Spatial Geometry: Plotly 3D Room Coordinates (X, Y, Z meters)       │
│   • 2D Architectural Layout View: Floor plan with device status overlays               │
│   • Thermodynamic Energy Modeling: Rated Wattage, Inverter Compressor Dynamic COP      │
│   • ASHRAE-55 PMV Thermal Comfort Index: Neutral Target Band [-0.5, +0.5]              │
│   • Peak Demand Limiter: Threshold monitoring & load-shedding alerts                   │
│   • Interactive What-If Simulator: Immediate kWh, ₹ INR, and CO2 reduction scenarios   │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │ Normalized TwinOutput State Payload
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         3. GENAI ADVISORY & SCADA AUTOMATION                           │
│   • In-Memory Execution: Google Gemini 3.8 Flash via OpenAI SDK (or HTTP Fallback)     │
│   • Facility Executive Summary: High-level sustainability insights                     │
│   • Actionable Recommendations: Quantified kWh and ₹ INR savings per intervention      │
│   • Interactive Facility Q&A: Natural language building audit & troubleshooting        │
│   • Industrial SCADA Dispatch: Synthesized BACnet / Modbus protocol instructions       │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start & Launch

### Prerequisites
- Python 3.10 – 3.14
- Recommended packages: `streamlit`, `ultralytics`, `torch`, `opencv-python`, `plotly`, `pandas`, `openai`, `pydantic`, `python-dotenv`

### Option 1: Single Terminal Command (Recommended)
From the repository root:

```powershell
streamlit run "digital twin/app.py"
```

The unified dashboard will immediately open in your browser at:
$$\text{http://localhost:8501}$$

### Option 2: 1-Click Launchers (Windows)
* Double-click **`run_demo.bat`**  
* Or run in PowerShell: **`./run_demo.ps1`**

---

## 🖥️ Dashboard Features & Pipeline Breakdown

### Tab 1: Live CV Occupancy & Room Ingestion
* **Multi-Modal Input**:
  * 📸 **Live Webcam**: Real-time camera feed capture (`st.camera_input`).
  * 📁 **Upload Image File**: Supports `.jpg`, `.jpeg`, `.png`, and `.webp`.
  * 🖼️ **Sample Room Photo**: Pre-packaged benchmark room image (`cv/room.jpeg`).
  * 🧪 **Benchmark Test Cases**: Built-in test scenarios from `test_all_cases.json` (e.g. Empty Room Lights ON, Busy Classroom, Low Occupancy AC Over-cooling).
  * 🎛️ **Mock / Calibration Sliders**: Hardware-independent fallback mode to calibrate occupants, seats, lights, AC, and fans manually.
* **YOLOv8 Detection**:
  * Detects persons, chairs/desks, displays/laptops, and lighting fixtures.
  * Spatial **IoU (Intersection-over-Union)** mapping determines true seat occupancy.
  * Overlays a high-contrast HUD telemetry banner directly onto the annotated image frame.

### Tab 2: 3D Digital Twin & Energy Simulation
* **Spatial Perspectives**:
  * 🌐 **Interactive 3D Digital Twin**: Rendered in Plotly 3D with 360° orbit, zoom, and pan controls. Accurately plots occupants at floor level ($z = 0.85\text{m}$), desks & seating ($z = 0.45\text{m}$), and luminaires/fans at ceiling level ($z = 2.9\text{m}$).
  * 📐 **2D Architectural Floor Plan**: High-contrast top-down floor layout with category markers.
* **Building Physics & Energy KPIs**:
  * Real-time metrics: Active Power (W/kW), Energy Draw (kWh), Running Cost (₹ INR), Carbon Footprint ($kg\text{ CO}_2$), and Wasted Power.
  * **ASHRAE-55 PMV Comfort Index**: Predicted Mean Vote thermal comfort evaluation (Optimal, Over-Cooled, Warm).
  * **Dynamic Inverter COP**: Realistic temperature-dependent compressor efficiency curve.
  * **Peak Demand Limiter**: Visual ceiling monitor (`NOMINAL`, `APPROACHING_LIMIT`, `EXCEEDED`).
* **Interactive What-If Scenario Simulator**:
  * Toggle phantom load cutoffs, adjust thermostats to 24.5 °C (ASHRAE Eco Setpoint), and simulate daylight harvesting dimming.
  * Live before-and-after bar charts calculate instant hourly and monthly financial savings (₹ INR).

### Tab 3: GenAI Advisory & SCADA Optimization
* **Autonomous LLM Sustainability Analyst**:
  * Ingests the Digital Twin output state and generates an executive sustainability summary for facility managers.
  * Provides prioritized, quantified energy intervention cards with expected % savings, kWh saved, and ₹ INR saved.
* **Interactive Facility Q&A Assistant**:
  * Ask natural language questions or use one-click prompt chips (*"Over-cooling Audit"*, *"Peak Demand Mitigation"*).
* **SCADA / BACnet Command Dispatcher**:
  * Automatically synthesizes machine-executable BACnet instructions (e.g., `WRITE ROOM_101:TEMP_SETPOINT_C = 24.5`, `WRITE ROOM_101:LIGHTING_RELAY = 0`).
  * Interactive dispatch button logs timestamped execution confirmations to a simulated PLC controller log.

### Tab 4: Telemetry History & Data Export
* **Historical Audit Trail**: Logs every session reading with accumulated energy and financial savings over time.
* **Data Export**: 1-click JSON download buttons for both current room state (`twin_ROOM_101.json`) and historical telemetry (`twin_history.json`).

---

## 🛠️ Refactoring & Architectural Fixes

| Problem in Original Codebase | Solution Implemented |
| :--- | :--- |
| **Decoupled File-Path Bugs** (`cv_output.json` written/read across mismatched working directories) | Replaced file coupling with direct in-memory Python calls and shared `st.session_state` pipelines (`cv_reading` $\rightarrow$ `twin_result` $\rightarrow$ `genai_result`). |
| **Fragmented Server Architecture** (Required separate FastAPI server process for GenAI) | Embedded `analyze_room` directly into Streamlit via in-memory function calls reading `.env`. Added a fallback toggle to HTTP mode (`http://127.0.0.1:8000`). |
| **Python 3.14 & PyTorch Serialization Warnings** (`FutureWarning`, `weights_only=False`) | Filtered serialization warnings and wrapped Ultralytics/PyTorch inference in safe `try-except` blocks. |
| **Hardware Dependency & Model Missing Crashes** | Added automatic graceful fallback to simulated mock detector sliders if no GPU or YOLO weights are found. |
| **Schema Incompatibility on Null Values** (`utilisation_pct: float` crashed on rooms without seats) | Updated `genai/schemas.py` to `Optional[float] = None` and made `_fallback` in `genai/genai_service.py` completely `None`-safe. |
| **Theme Inconsistency in Dark / Light Mode** | Styled all UI components using CSS variables (`var(--secondary-background-color)`, `var(--text-color)`) and transparent Plotly canvases (`rgba(0,0,0,0)`). |

---

## 📂 Project Structure

```
hackDigitalTwinOCT2026/
├── digital twin/
│   ├── app.py                  # ⭐ Unified Streamlit Application (Tabs 1, 2, 3, 4)
│   ├── cv_module.py            # YOLO vision engine with PyTorch 3.14 safety wrappers
│   ├── visualizer_3d.py        # 3D spatial twin and 2D architectural layout generator
│   ├── engine.py               # Energy, ASHRAE-55 PMV comfort & SCADA telemetry engine
│   ├── config.py               # Appliance wattages, room classifications, and tariffs
│   ├── storage.py              # Persistence helpers for room settings and history
│   ├── test_all_cases.json     # Benchmark scenario presets
│   ├── yolov8n.pt              # Pre-bundled YOLO model weights (ready out-of-the-box)
│   └── tests/
│       └── test_engine.py      # Unit test suite (100% passing)
├── cv/
│   ├── room_detector.py        # Standalone CV detection utility
│   ├── cv_to_twin.py           # Legacy CV adapter
│   └── room.jpeg               # Sample room benchmark photo
├── genai/
│   ├── genai_service.py        # LLM sustainability analyst + rule-based SCADA fallback
│   ├── schemas.py              # Pydantic schemas (None-safe TwinOutput & GenAIInput)
│   ├── llm.py                  # OpenAI / Gemini API connector with dynamic .env loader
│   ├── main.py                 # Optional standalone FastAPI backend
│   └── .env                    # LLM configuration (Gemini 3.8 Flash credentials)
├── .env                        # Root environment variables file
├── run_demo.bat                # 1-Click Windows Batch launcher
├── run_demo.ps1                # 1-Click PowerShell launcher
├── README.md                   # Complete system documentation
└── README_DEMO.md              # Demonstration walkthrough guide
```

---

## ⚙️ Configuration & Environment Variables

Create or edit `.env` in the project root:

```env
LLM_PROVIDER=openai
LLM_API_KEY=your_gemini_or_openai_api_key_here
LLM_MODEL=gemini-3.8-flash
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
```

> **Note**: If `LLM_API_KEY` is not provided or rate limits are reached, the application automatically engages the **Physics-Informed SCADA Optimization Fallback**, keeping all recommendations and savings calculations fully functional without interruptions.

---

## 🧪 Unit Testing & Verification

Run the test suite to verify calculation accuracy and schema integrity:

```powershell
python -m unittest "digital twin/tests/test_engine.py"
```

All 7 core tests validate:
- Appliance label categorization mapping (`fan`, `ac`, `light`, `computer`, `screen`)
- Telemetry input validation & empty room detection
- Phantom energy consumption calculations
- Measured energy vs. rated watt estimate overrides

---

## 👥 Credits & Hackathon Context
Developed for **`hackDigitalTwinOCT2026`** as an autonomous, closed-loop green building facility optimization platform.
