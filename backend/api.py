import pandas as pd

def get_metrics():
    df = pd.read_csv("backend/federated_metrics.csv")

    summary = (
        df.groupby("client")[["accuracy", "loss"]]
        .mean()
        .reset_index()
        .to_dict(orient="records")
    )

    return {
        "rounds": df["round"].max(),
        "clients": summary
    }
