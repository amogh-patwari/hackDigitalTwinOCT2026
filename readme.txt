# Green Building Digital Twin

A software-driven Green Building Digital Twin prototype built with Streamlit, Plotly, and Python. It ingests Computer Vision (CV) detection telemetry, computes occupancy and room utilisation metrics, estimates appliance energy consumption and carbon emissions, detects anomalies, and generates structured output feeds for downstream Generative AI analysis.

---

## Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Inputs["1. Telemetry Ingestion"]
        CV_File["CV Detections JSON<br/>(File Upload or input/ folder)"]
        UI_Settings["User Assumptions<br/>(Tariff, Duration, Conf-threshold)"]
        Room_Meta["Room Settings<br/>(Type, Area in data/room_settings.json)"]
    end

    subgraph Processing["2. Digital Twin Engine (engine.py)"]
        Validation["Schema & Data Validation<br/>(Counts, Types, Bounding Limits)"]
        UtilCalc["Space Utilisation<br/>(Occupancy Rate, Area/Person)"]
        EnergyCalc["Energy & Carbon Estimation<br/>(Appliance State * Rated Watts * Duration)"]
        Anomaly["Anomaly & Waste Detection<br/>(Empty-room power draw, Overcapacity)"]
    end

    subgraph Visualization["3. Interactive Dashboard (app.py)"]
        Overview["Campus Overview & Analytics"]
        Floorplan["2D Spatial Room Layout (Plotly)"]
        Sim["What-If Scenario Simulator"]
    end

    subgraph Outputs["4. Structured Outputs & Persistence (storage.py)"]
        TwinRoom["output/twin_&lt;room_id&gt;.json"]
        TwinAll["output/twin_all.json"]
        History["output/history.json"]
        GenAI["Downstream Generative AI / Agent API"]
    end

    CV_File --> Validation
    UI_Settings --> EnergyCalc
    Room_Meta --> UtilCalc

    Validation --> UtilCalc
    Validation --> EnergyCalc
    UtilCalc --> Anomaly
    EnergyCalc --> Anomaly

    Anomaly --> Overview
    Anomaly --> Floorplan
    Anomaly --> Sim

    Anomaly --> TwinRoom
    Anomaly --> TwinAll
    Anomaly --> History
    TwinRoom --> GenAI
    TwinAll --> GenAI
```

---

## Key Features

* **CV Telemetry Ingestion**: Validates real-time or batch JSON feeds containing detected individuals, object bounding coordinates, and appliance power states.
* **Space Analytics**: Evaluates total seat occupancy versus capacity and checks for spatial crowding against minimum threshold standards.
* **Energy & Footprint Modeling**: Estimates real-time power draw ($W$), cumulative energy ($kWh$), electricity costs ($\text{INR}$), and $CO_2$ equivalent emissions based on Indian grid factors ($0.71\text{ kg } CO_2 / kWh$). Accepts direct meter readings when available.
* **Real-Time Anomaly & Waste Alerts**: Triggers alerts for active climate control or lighting in unoccupied rooms, low-utilisation spaces running cooling systems, and sensor count discrepancies.
* **Interactive What-If Simulation**: Models potential cost, energy, and carbon savings from targeted operational policy changes (e.g., automated cut-offs in vacant rooms).
* **GenAI-Ready Output Pipeline**: Writes atomic, validated JSON schemas to disk for consumption by recommendation agents.

---

## Directory Layout

```text
codeclash/
├── app.py                 # Streamlit dashboard interface & interactive charts
├── config.py              # System constants, appliance wattages, thresholds
├── engine.py              # Pure validation, twin math, and alert generation
├── storage.py             # File I/O, atomic JSON writes, and settings storage
├── requirements.txt       # Production dependencies (streamlit, plotly, pandas)
├── README.md              # Project documentation
├── data/
│   ├── .gitkeep
│   └── room_settings.json # Persisted room configurations (type, floor area)
├── input/
│   └── .gitkeep           # Target directory for incoming CV JSON drops
├── output/
│   ├── .gitkeep
│   ├── twin_<room>.json   # Latest computed state per room for GenAI
│   ├── twin_all.json      # Aggregated state across all rooms
│   └── history.json       # Historical telemetry and waste records
└── tests/
    └── test_engine.py     # Unit test suite for validation and math logic
```

---

## Installation & Setup

### Prerequisites
* Python 3.10+
* Git

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# Create and activate a clean virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

### Launch Dashboard

```bash
streamlit run app.py
```

*Or via python module invocation:*
```bash
python -m streamlit run app.py
```

The web dashboard will be accessible locally at `http://localhost:8501`.

### Windows Execution Troubleshooting
If running `python` launches the Windows App Execution Alias (Microsoft Store / Python Install Manager popup):
1. **Disable execution aliases**: Navigate to **Windows Settings > Apps > Advanced app settings > App execution aliases**, and toggle off `python.exe` and `python3.exe`.
2. **Use direct environment path**: Invoke the virtual environment python directly:
   ```powershell
   & ".\.venv\Scripts\python.exe" -m streamlit run app.py
   ```

---

## Verification & Testing

To run the unit test suite across engine validation routines and mathematical calculations:

```bash
python -m unittest discover tests -v
```

---

## Input / Output Schemas

### Input Contract (CV Detection JSON)
Each reading provided to `input/` or uploaded via UI must adhere to:
```json
{
  "room_id": "CR-101",
  "timestamp": "2026-10-11T12:30:00",
  "people_count": 18,
  "seats_total": 40,
  "seats_occupied": 18,
  "measured_energy_kwh": null,
  "objects": [
    {
      "type": "ac",
      "x": 0.45,
      "y": 0.12,
      "confidence": 0.94,
      "state": "on"
    }
  ]
}
```

### Output Contract (GenAI Feed - `output/twin_all.json`)
```json
[
  {
    "room_id": "CR-101",
    "timestamp": "2026-10-11T12:30:00",
    "utilisation_pct": 45.0,
    "energy_kwh_est": 1.5,
    "cost_inr_est": 12.0,
    "co2_kg_est": 1.065,
    "alerts": [],
    "data_source": "estimated"
  }
]
```
