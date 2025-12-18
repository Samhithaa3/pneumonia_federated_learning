import pandas as pd
import os

CSV_PATH = os.path.join("backend", "federated_metrics.csv")

def get_metrics():
    if not os.path.exists(CSV_PATH):
        return []

    df = pd.read_csv(CSV_PATH)
    return df.to_dict(orient="records")
