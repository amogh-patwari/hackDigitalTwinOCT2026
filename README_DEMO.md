# Green Building Digital Twin & Autonomous Energy Optimizer
### Project: `hackDigitalTwinOCT2026`

---

## 1. System Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                        LIVE SENSING LAYER                              │
│   • Live Laptop / USB Webcam Stream (30 FPS)                           │
│   • Multi-Class YOLOv8 Detection: Person, Seats, Screens, Appliances   │
│   • Adaptive Luminaire Light Sensing (Luminance Contrast Analysis)     │
│   • Seat Utilization (Spatial IoU Person-to-Chair Mapping)             │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Telemetry JSON (every 1.0s)
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   PHYSICS-INFORMED DIGITAL TWIN                        │
│   • Thermal Heat Balance: Q_total = Q_occ + Q_envelope + Q_appliances  │
│   • Inverter Compressor COP Curve: Dynamic lift & ambient degradation │
│   • ASHRAE-55 PMV Comfort Index: Neutral target [-0.5, +0.5]           │
│   • Peak Demand Limiter: Automated multi-stage load shedding ceiling   │
│   • Time-of-Day (ToD) Dynamic Tariffs: Peak (₹12.5), Normal (₹7.8)     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Real-time Telemetry & Anomaly Trigger
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   GENAI OPERATIONS AGENT (Gemini 3.8)                  │
│   • Anomaly Root-Cause Analysis (Phantom loads, over-cooling, peaks)   │
│   • Automated BMS BACnet / Modbus Dispatch Commands                    │
│   • Direct ROI Calculations: ₹ saved/hr, monthly loss, CO2 avoided     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Closed-Loop Control Actuation
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   LIVE SCADA WEB CONSOLE (Port 8000)                   │
│   • Real-Time Video Viewport with AI Bounding Box HUD                  │
│   • Live Demand Limit Progress Meter (Green -> Amber -> Red)           │
│   • 1-Click "Apply Optimization Ticket" Closed-Loop Actuation          │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Quick Start: Launching the Live Working Demo

### Option A: One-Click Launch (Recommended)
Double-click:
```bat
run_demo.bat
```
*(or in PowerShell run `./run_demo.ps1`)*

### Option B: Manual Command Line
From this project directory (`dsu`):
```bash
python -m uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```
Open your browser to: **`http://localhost:8000`**

---

## 3. Live Demo Hackathon Presentation Flow (3-Minute Script)

When demonstrating to judges, follow this sequence:

### Act 1: The Problem (Zero-Occupancy Phantom Waste) — *Minute 1*
1. On the console, under **Stream Source**, select **`SIMULATION: EMPTY LAB (PHANTOM LOAD)`** or cover your webcam.
2. In **Manual Overrides**, turn **Lighting Relay ON**, **HVAC Mode to HIGH (19°C)**, and **Ventilation Fan ON**.
3. Point to the KPI dashboard:
   - **Occupancy**: `0 Persons`
   - **Active Load**: `5.1 kW` (Red **P_WASTE** alert!)
   - **Burn Rate**: `₹39.78/hr`
   - **Monthly Loss**: `₹60,000+` wasted cooling empty desks!

### Act 2: Real-Time Camera AI Vision — *Minute 2*
1. Switch **Feed Source** to **`LIVE_WEBCAM`**.
2. Wave at your laptop camera:
   - Notice the live video feed displays real-time bounding boxes around you with **`PERSON [0.91]`** and top HUD telemetry:
     `AI VISION | OCCUPANTS: 1 | SEATS: 1/1 | LIGHTS: ON (88%)`
   - Show that people count updates dynamically with zero lag and zero flicker.

### Act 3: Advanced Energy Demand Limiting & GenAI Optimization — *Minute 3*
1. Point to the **Demand Ceiling Gauge**:
   - Show how when setpoint is set too cold (e.g. 19°C), the load hits **4.5 kW**, triggering the **`EXCEEDED`** status.
   - Show the **ASHRAE-55 PMV** comfort indicator (`PMV: -1.2 | Over-cooling`).
2. Click **`Execute Anomaly Audit`**:
   - Google Gemini GenAI analyzes the room thermodynamics, identifies root cause, and generates an official **Operations Dispatch Ticket** with BACnet register commands:
     ```text
     WRITE ROOM_101:TEMP_SETPOINT_C = 24.5
     WRITE ROOM_101:INVERTER_MOD = 0.82
     WRITE ROOM_101:LIGHTING_PWM_DUTY = 65
     ```
3. Click **`Apply Optimization Ticket`**:
   - Watch the closed-loop actuation in action:
     - Thermostat instantly shifts to energy-optimal **24.5°C ECO**.
     - Demand bar drops back into the safe green zone.
     - Burn rate plummets by 32%, saving thousands in electric bills and cutting carbon emissions!

---

## 4. Key Improvements Implemented

| Area | Before | Now (Upgraded) |
| :--- | :--- | :--- |
| **Camera Feed** | Dead `<video>` element with zero browser detections | **Live real-time webcam frame streaming** with YOLOv8 bounding boxes, confidence badges & top HUD. |
| **Object Detection** | Prompt matching prone to misses & duplicate fan boxes | **Robust multi-class detection** (people, seats, lights, displays) + category deduplication. |
| **Lighting Sensor** | Crude whole-frame brightness | **Adaptive luminaire contrast sensing** ($L_{core} / L_{ambient}$) immune to window sunlight. |
| **Energy Model** | Static addition: $0.9 + 0.3 + 2.2$ kW | **Physics-based Thermal Model**: conduction, metabolic heat, Inverter COP curve & ASHRAE-55 PMV comfort. |
| **Cost & Limits** | Flat tariff only | **Demand Ceiling Limiter** with multi-stage load shedding + **Time-of-Day (ToD)** tariffs. |
| **Actuation** | Theoretical JSON | **Direct BMS BACnet / Modbus dispatch commands** with 1-click closed-loop actuation. |

---

## 5. Git & GitHub Branching Guide

To keep your `main` branch completely untouched, push your work on a feature branch:

```bash
# 1. Initialize git (if not already done)
git init

# 2. Commit the base pristine state to main
git add -A
git commit -m "Base project setup"

# 3. Create and switch to your feature branch
git checkout -b feature/live-demo-cv-energy-optimization

# 4. Add the GitHub remote for your repo
git remote add origin https://github.com/iamcodinghere22/hackDigitalTwinOCT2026.git

# 5. Push your feature branch safely to GitHub (without touching main!)
git push -u origin feature/live-demo-cv-energy-optimization
```
