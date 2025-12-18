Pneumonia Federated Learning

Overview
- Centralized and federated learning for pneumonia X-ray classification.
- Backend serves APIs for inference and model management.
- Streamlit UI provides a simple dashboard for predictions and metrics.

Project Structure
- backend/: API, models, loaders, prediction, and saved artifacts.
- federated/: Federated server and client scripts.
- training/: Centralized training script(s).
- data/chest_xray/: Dataset and client splits (if any).
- ui/: Streamlit app entry (`app.py`).
- report/: Project report (`project_report.pdf`).
- requirements.txt: Python dependencies.

Quick Start
1) Create and activate a virtual environment
   - macOS/Linux:
     python3 -m venv .venv
     source .venv/bin/activate

2) Install dependencies
   pip install -r requirements.txt

3) Run backend API (FastAPI/Uvicorn)
   python -m uvicorn backend.api:app --reload

4) Run Streamlit UI
   streamlit run ui/app.py

5) Optional: Central training
   python training/train_central.py

6) Optional: Federated experiments (example)
   - Start server: python federated/fl_server.py
   - Start clients (separate terminals): python federated/fl_client.py --client-id <id>

Notes
- Place dataset under data/chest_xray/.
- Model weights and metrics are stored under backend/.
