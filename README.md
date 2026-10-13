Markdown# 🏢 Green Building Digital Twin & AI Energy Optimizer

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit UI](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI Framework](https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![YOLOv8 Vision](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=yolo&logoColor=black)](https://docs.ultralytics.com/)
[![Gemini LLM](https://img.shields.io/badge/Google-Gemini%202.5%20Flash-8E75B2?logo=google&logoColor=white)](https://ai.google.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An intelligent building energy management platform combining **real-time Computer Vision occupancy tracking**, **physics-informed thermodynamic simulation**, and **LLM-driven energy optimization recommendations**.

---

## 📌 Table of Contents
1. [Overview & Key Features](#-overview--key-features)
2. [System Architecture](#-system-architecture)
3. [End-to-End Pipeline & Data Flow](#-end-to-end-pipeline--data-flow)
4. [Repository File Tree](#-repository-file-tree)
5. [Prerequisites](#-prerequisites)
6. [Installation & Setup](#-installation--setup)
7. [Environment Configuration](#-environment-configuration)
8. [Running the Application](#-running-the-application)
9. [Subsystem Deep Dive](#-subsystem-deep-dive)
10. [REST API Specification](#-rest-api-specification)
11. [Troubleshooting & FAQs](#-troubleshooting--faqs)

---

## 🌟 Overview & Key Features

Modern building automation systems typically run on rigid, static time-of-day timers that heat, cool, and illuminate unoccupied spaces. This platform replaces blind scheduling with an end-to-end feedback loop:

* **Real-Time Occupancy Analytics:** Computer vision detects real-time human presence and chair utilization without requiring invasive IoT wearables.
* **Physics-Informed Digital Twin:** Models building thermodynamics in real time, calculating envelope conductive gains, solar load, and metabolic heat dissipation ($q_{occ} = N \times 100\text{ W}$).
* **3D Interactive Telemetry:** Renders real-time spatial heatmaps, HVAC vent vectors, and room occupancy states using Plotly.
* **Autonomous LLM Advisory:** Translates instantaneous sensor telemetry into optimal HVAC thermostat setpoints, variable fan speeds, and LED dimming profiles via Gemini 2.5 Flash.

---

## 🏛 System Architecture

```mermaid
graph TD
    subgraph CV_Layer["1. Computer Vision Layer (cv/)"]
        CAM["Camera Stream / Local Images"] -->|RGB Frame Matrix| YOLO["YOLOv8 Nano Inference Engine"]
        YOLO -->|Bounding Box Detections| COUNT["Occupant & Seating Counter"]
        COUNT -->|Stream JSON Telemetry| JSON_BUS[("cv_output.json")]
    end

    subgraph Twin_Layer["2. Digital Twin & Physics Simulation Layer (digital twin/)"]
        JSON_BUS -->|Polled Ingestion| ENGINE["Physics Simulation Engine"]
        EXT_ENV["Ambient Weather & Solar Radiation"] --> ENGINE
        CONFIG["HVAC & Building Envelope Baselines"] --> ENGINE
        ENGINE -->|Thermodynamic Modeling| METRICS["Energy & Power Metrics (kW / kWh)"]
        METRICS -->|Render Mesh Coordinates| PLOT3D["Plotly 3D Digital Twin Visualizer"]
        METRICS --> UI["Streamlit Dashboard UI (app.py)"]
    end

    subgraph GenAI_Layer["3. Generative AI Advisory Layer (genai/)"]
        UI -->|POST Telemetry Payload| FASTAPI["FastAPI Inference Server (main.py)"]
        FASTAPI --> SCHEMAS["Pydantic Input/Output Schemas"]
        SCHEMAS --> PROMPT["Contextual System Prompt Engine"]
        PROMPT --> GEMINI["Google Gemini 2.5 Flash / OpenAI Adapter"]
        GEMINI -->|Structured JSON Advisory| FASTAPI
        FASTAPI -->|Optimization Plan| UI
    end

    UI -.->|Operator SCADA Control Setpoints| CONFIG

    style YOLO fill:#00b4d8,stroke:#03045e,stroke-width:2px,color:#fff
    style ENGINE fill:#06d6a0,stroke:#073b4c,stroke-width:2px,color:#fff
    style FASTAPI fill:#7209b7,stroke:#3a0ca3,stroke-width:2px,color:#fff
    style UI fill:#f72585,stroke:#7209b7,stroke-width:2px,color:#fff
🔄 End-to-End Pipeline & Data FlowCode snippetsequenceDiagram
    autonumber
    actor FacilityMgr as Facility Engineer
    participant CV as CV Pipeline (cv_to_twin.py)
    participant Bus as Shared Bus (cv_output.json)
    participant Twin as Streamlit UI (app.py)
    participant Engine as Physics Simulator (engine.py)
    participant GenAI as GenAI Service (genai/main.py)

    Note over CV,Bus: Edge Video Ingestion
    CV->>CV: Ingest frame & run YOLOv8 object detection
    CV->>Bus: Atomically write detected counts {people: N, seats: S}

    Note over Bus,Twin: Telemetry Synchronization
    Twin->>Bus: Poll live occupancy update
    Twin->>Engine: Run compute_thermal_load(occupants, ambient_temp, setpoint)
    Engine-->>Twin: Return total load (kW), heat gain, and baseline cost
    Twin->>Twin: Re-render 3D spatial twin and telemetry cards

    Note over Twin,GenAI: Real-Time Optimization Request
    FacilityMgr->>Twin: Click "Generate AI Optimization Plan"
    Twin->>GenAI: POST /analyze {room_id, occupants, current_setpoint, power_kw}
    GenAI->>GenAI: Construct prompt with building efficiency baselines
    GenAI-->>Twin: Return structured advisory {setpoint: 24.5C, dimming: 30%, savings_kwh: 2.15}
    Twin-->>FacilityMgr: Render recommendations, projected cost curtailment, & control toggles
📂 Repository File TreePlaintexthackDigitalTwinOCT2026/
├── cv/
│   ├── cv_to_twin.py            # Active CV daemon streaming detection counts
│   ├── room_detector.py         # Ultralytics inference & bounding box tracker
│   ├── room.jpeg                # Default verification and testing frame
│   ├── sample_output.json       # Telemetry reference schema
│   └── requirements.txt         # ultralytics>=8.1, opencv-python
├── digital twin/
│   ├── app.py                   # Main Streamlit web application & control room
│   ├── engine.py                # Thermal calculations and thermodynamic equations
│   ├── visualizer_3d.py         # Plotly 3D spatial room model renderer
│   ├── config.py                # Setpoints, comfort bands, and building properties
│   ├── storage.py               # Local state management & JSON serialization
│   ├── cv_output.json           # Shared IPC telemetry state file
│   ├── yolov8n.pt               # YOLOv8 Nano lightweight pretrained model
│   └── requirements.txt         # streamlit, plotly, pandas
├── genai/
│   ├── main.py                  # FastAPI server exposing AI advisory endpoints
│   ├── genai_service.py         # Prompt orchestration and response parsing
│   ├── llm.py                   # OpenAI-compatible API client integration
│   ├── schemas.py               # Pydantic request and response schemas
│   ├── env                      # Environment variables template
│   └── requirements.txt         # fastapi, uvicorn, openai, pydantic
└── README.md                    # Project documentation
⚡ PrerequisitesPython Version: Python 3.10 to 3.12 (Note: Avoid Python 3.14+ due to upstream PyTorch JIT deprecation notices).Hardware Acceleration (Optional): NVIDIA GPU with CUDA drivers enabled for faster YOLO inference.API Credentials: Google AI Studio Gemini API Key (or OpenAI API Key).📥 Installation & SetupClone the repository:Bashgit clone [https://github.com/iamcodinghere22/hackDigitalTwinOCT2026.git](https://github.com/iamcodinghere22/hackDigitalTwinOCT2026.git)
cd hackDigitalTwinOCT2026
Create and activate a virtual environment (Recommended):Bash# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
Install dependencies across all subsystems:Bashpip install -r cv/requirements.txt
pip install -r "digital twin/requirements.txt"
pip install -r genai/requirements.txt
🔐 Environment ConfigurationCreate a .env file inside the genai/ directory:Bash# On Linux / macOS
cp genai/env genai/.env

# On Windows (PowerShell)
Copy-Item "genai/env" "genai/.env"
Edit genai/.env to include your model configurations:Code snippetLLM_PROVIDER=openai
LLM_API_KEY=your_gemini_or_openai_api_key_here
LLM_MODEL=gemini-2.5-flash
LLM_BASE_URL=[https://generativelanguage.googleapis.com/v1beta/openai/](https://generativelanguage.googleapis.com/v1beta/openai/)
PowerShell Session Setup:PowerShell$env:LLM_PROVIDER="openai"
$env:LLM_API_KEY="your_api_key_here"
$env:LLM_MODEL="gemini-2.5-flash"
$env:LLM_BASE_URL="[https://generativelanguage.googleapis.com/v1beta/openai/](https://generativelanguage.googleapis.com/v1beta/openai/)"
🚀 Running the ApplicationTo run the complete pipeline, open three terminal tabs inside the repository root:Code snippetgraph LR
    T1["Terminal 1: GenAI Server<br/><code>python genai/main.py</code>"]
    T2["Terminal 2: Digital Twin UI<br/><code>streamlit run 'digital twin/app.py'</code>"]
    T3["Terminal 3: CV Loop<br/><code>python cv/cv_to_twin.py</code>"]

    T1 -.->|HTTP :8000| T2
    T3 -.->|cv_output.json| T2
Terminal 1: Start the GenAI BackendBashpython genai/main.py
Service Endpoint: http://127.0.0.1:8000Swagger Documentation: http://127.0.0.1:8000/docsTerminal 2: Launch the Digital Twin DashboardBashstreamlit run "digital twin/app.py"
Web UI: http://localhost:8501Terminal 3: Run the CV Detection LoopBashpython cv/cv_to_twin.py
Continuously performs inference on the camera feed or test image and updates digital twin/cv_output.json.🧠 Subsystem Deep Dive1. Computer Vision Layer (cv/)Detection Model: YOLOv8 Nano (yolov8n.pt) optimized for low-latency CPU and edge inference.Inference Pipeline: Detects people and furniture entities, calculating live space occupancy and density.Decoupled Telemetry: Outputs data via atomic writes to cv_output.json to prevent pipeline stalls if the frontend reloads.2. Physics & Digital Twin Simulator (digital twin/)Sensible Heat Equation:$$Q_{total} = Q_{envelope} + Q_{solar} + (N_{people} \times 100\text{ W}) + Q_{equipment}$$HVAC Energy Draw: Models compressor electrical consumption based on the thermal delta between ambient outdoor air and the thermostat setpoint.3D Space Mapping: Renders a 3D building visualization using Plotly with dynamic color mapping based on thermal and occupancy variations.3. Generative AI Advisory Engine (genai/)Reasoning Flow: Formulates optimization strategies considering human comfort limits (ASHRAE Standard 55).Predictive Control: Suggests gradual pre-cooling, variable-frequency fan adjustment, and zone-based lighting dimming.📡 REST API SpecificationAnalyze and Optimize ZonePOST /analyzeRequest PayloadJSON{
  "room_id": "Executive-Hall-01",
  "occupants": 3,
  "ambient_temp": 31.5,
  "current_setpoint": 20.0,
  "current_power_kw": 7.4
}
Response PayloadJSON{
  "status": "success",
  "recommended_setpoint": 23.5,
  "lighting_dim_pct": 25,
  "estimated_hourly_savings_kwh": 1.85,
  "reasoning": "Occupancy is low (3 people) relative to the zone volume. Increasing the cooling setpoint by 3.5°C reduces compressor workload while maintaining comfort within the ASHRAE band."
}
🛠 Troubleshooting & FAQsQ: Why does cv_to_twin.py say torch.jit.load is not supported in Python 3.14+?A: Python 3.14 contains experimental changes that conflict with recent PyTorch releases. Use Python 3.10, 3.11, or 3.12 in your virtual environment.Q: The Digital Twin shows 0 people even though the CV script is running.A: Check whether cv/room.jpeg contains visible human figures or whether your camera index is correct in cv/room_detector.py. You can verify by opening digital twin/cv_output.json and checking the "people" field.Q: The AI Optimization tab in Streamlit shows a Connection Error.A: Make sure Terminal 1 is running python genai/main.py and that port 8000 is open and accessible.📄 LicenseThis project is licensed under the MIT License.
