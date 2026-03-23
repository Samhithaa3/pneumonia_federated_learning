# Pneumonia Detection - Setup & Running Guide

## Quick Start (1 Command)

```bash
# Terminal 1 - Backend
cd /Users/samhithapatnam/Desktop/pneumonia_federated_learning
source venv/bin/activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 - Frontend
cd /Users/samhithapatnam/Desktop/pneumonia_federated_learning
source ui/ui_venv/bin/activate
streamlit run ui/app.py --server.port 8501
```

## Access Points

- **Streamlit UI**: http://localhost:8501 (Dashboard & Predictions)
- **Backend API**: http://localhost:8000 (REST API)
- **API Docs**: http://localhost:8000/docs (Swagger UI)
- **API Info**: http://localhost:8000/info (Model Info)

## Project Structure

```
backend/
├── main.py              # FastAPI server with endpoints
├── model.py             # PneumoniaCNN architecture
├── model_loader.py      # Model loading utilities
├── central_model.pth    # Trained model weights
├── api.py               # Additional API routes
└── predict.py           # Prediction utilities

ui/
├── app.py              # Streamlit dashboard
└── ui_venv/            # Frontend virtual environment

federated/
├── fl_server.py        # Federated learning server
└── fl_client.py        # Federated learning clients

training/
└── train_central.py    # Central training script

data/
└── chest_xray/         # Dataset
```

## Features

✅ **Real-time Predictions** - Upload X-ray images for pneumonia detection
✅ **Interactive Visualizations** - Plotly graphs + data tables
✅ **Federated Learning Metrics** - Track distributed model performance
✅ **Client-wise Analytics** - Per-client accuracy and loss tracking
✅ **Model Comparison** - Central vs Federated model accuracy
✅ **RESTful API** - Full API documentation with Swagger

## API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Health check & model status |
| `/info` | GET | API & model information |
| `/predict` | POST | Predict pneumonia from X-ray image |
| `/federated/metrics` | GET | Federated training metrics |
| `/compare/central-vs-federated` | GET | Model comparison |

## Dependencies

- FastAPI & Uvicorn (Backend)
- Streamlit (Frontend)
- PyTorch (Model inference)
- Plotly (Interactive charts)
- Pandas (Data processing)

## Notes

- Images are preprocessed to 224x224 grayscale
- Predictions use sigmoid activation (0-1 confidence)
- Model automatically loaded from `backend/central_model.pth` if available
- Falls back to demo predictions if model unavailable
