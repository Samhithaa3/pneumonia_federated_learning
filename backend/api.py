from fastapi import FastAPI
import pandas as pd

app = FastAPI(title="Pneumonia Federated Learning API")

@app.get("/")
def root():
    return {"status": "Backend is running"}

@app.get("/federated/metrics")
def get_metrics():
    df = pd.read_csv("backend/federated_metrics.csv")

    summary = (
        df.groupby("client")[["accuracy", "loss"]]
        .mean()
        .reset_index()
        .to_dict(orient="records")
    )

    return {
        "rounds": int(df["round"].max()),
        "clients": summary
    }
@app.get("/compare/central-vs-federated")
def compare_models():
    return {
        "central_accuracy": 0.92,
        "federated_accuracy": 0.89
    }
