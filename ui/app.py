import streamlit as st
import requests
import pandas as pd

API = "http://127.0.0.1:8000"

st.set_page_config(layout="wide")
st.title("🫁 Pneumonia Detection AI")

# ---------------- SIDEBAR ----------------
st.sidebar.title("Project Info")
st.sidebar.markdown("""
**Model:** CNN + Federated Learning  
**Backend:** FastAPI  
**Frontend:** Streamlit  
**Use Case:** Clinical Decision Support
""")

page = st.sidebar.radio(
    "Select Page",
    [
        "Pneumonia Detection",
        "Federated Training Metrics",
        "Client-wise Performance",
        "Central vs Federated"
    ]
)

# ---------------- PNEUMONIA DETECTION ----------------
if page == "Pneumonia Detection":
    file = st.file_uploader("Upload Chest X-ray", type=["jpg", "jpeg", "png"])

    if file:
        st.image(file, caption="Uploaded X-ray", width=400)

        if st.button("Analyze X-ray"):
            with st.spinner("Analyzing..."):
                res = requests.post(
                    f"{API}/predict",
                    files={"file": file}
                )

                data = res.json()

                st.success(f"Prediction: {data['prediction']}")
                st.metric("Confidence", f"{data['confidence']*100:.2f}%")

                probs = data["probabilities"]
                df = pd.DataFrame.from_dict(
                    probs, orient="index", columns=["Probability"]
                )
                st.bar_chart(df)

# ---------------- FEDERATED METRICS ----------------
elif page == "Federated Training Metrics":
    data = requests.get(f"{API}/federated/metrics").json()
    df = pd.DataFrame(data["clients"])
    st.dataframe(df)

# ---------------- CLIENT-WISE ----------------
elif page == "Client-wise Performance":
    data = requests.get(f"{API}/federated/metrics").json()
    df = pd.DataFrame(data["clients"])
    st.bar_chart(df.set_index("client")[["accuracy", "loss"]])

# ---------------- CENTRAL VS FEDERATED ----------------
elif page == "Central vs Federated":
    data = requests.get(f"{API}/compare/central-vs-federated").json()
    df = pd.DataFrame({
        "Model": ["Central", "Federated"],
        "Accuracy": [
            data["central_accuracy"],
            data["federated_accuracy"]
        ]
    })
    st.bar_chart(df.set_index("Model"))
