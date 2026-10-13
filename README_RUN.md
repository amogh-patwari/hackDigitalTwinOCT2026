# Run everything
pip install -r server/requirements.txt
cd server && uvicorn app:app --reload --port 8000   # open http://localhost:8000
Streamlit twin (optional): cd "digital twin" && python -m streamlit run app.py
CV -> twin: python cv/cv_to_twin.py --source room.jpg --room-id R101 --out "digital twin/cv_output.json"
