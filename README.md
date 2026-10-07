# Green Building Digital Twin
Code Clash 2.0 | Problem Statement 04

## What it does
Uses computer vision to monitor occupancy, lighting and resource usage,
a digital twin to model and simulate the building, and generative AI to
produce energy-saving recommendations and reports.

## Architecture
CV -> Digital Twin -> GenAI -> Dashboard

## Setup
1. python -m venv venv
2. venv\Scripts\activate
3. pip install -r requirements.txt
4. Copy .env.example to .env and add your API key
5. uvicorn main:app --reload
6. Open http://localhost:8000/docs

## Team
- Samarth: Computer Vision
-Nishanth: Digital Twin
- Amogh: GenAI + Backend
