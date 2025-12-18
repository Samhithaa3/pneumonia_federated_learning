import streamlit as st
import requests
import pandas as pd
from PIL import Image
import io

# ================= CONFIG =================
API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Pneumonia Detection AI",
    layout="wide",
    page_icon="🫁"
)

# ================= SIDEBAR =================
st.sidebar.title("🫁 Project Info")
st.sidebar.markdown("""
**Project:** Pneumonia Detection  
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

# ================= HELPERS =================
def safe_json(response):
    try:
        return response.json()
    except Exception:
        return {}

def safe_get(url):
    try:
        return requests.get(url, timeout=5)
    except Exception:
        return None

def safe_post(url, files):
    try:
        return requests.post(url, files=files, timeout=10)
    except Exception:
        return None

# ================= PAGE: PREDICTION =================
if page == "Pneumonia Detection":
    st.title("🫁 Pneumonia Detection AI")

    uploaded_file = st.file_uploader(
        "Upload Chest X-ray",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded X-ray", width=350)

        if st.button("Analyze X-ray"):
            with st.spinner("Analyzing..."):
                res = safe_post(
                    f"{API_BASE}/predict",
                    files={"file": uploaded_file.getvalue()}
                )

                if not res:
                    st.error("❌ Backend not reachable")
                else:
                    data = safe_json(res)

                    prediction = data.get("prediction", "UNKNOWN")
                    confidence = data.get("confidence", 0.0)
                    probs = data.get("probabilities", {})

                    st.success(f"Prediction: **{prediction}**")
                    st.metric("Confidence", f"{confidence*100:.2f}%")

                    if isinstance(probs, dict) and len(probs) > 0:
                        df = pd.DataFrame(
                            list(probs.items()),
                            columns=["Class", "Probability"]
                        )
                        st.bar_chart(df.set_index("Class"))

# ================= PAGE: FEDERATED METRICS =================
elif page == "Federated Training Metrics":
    st.title("📊 Federated Learning Metrics")

    res = safe_get(f"{API_BASE}/federated/metrics")

    if not res:
        st.error("❌ Backend not reachable")
    else:
        data = safe_json(res)
        clients = data.get("clients", [])

        if not isinstance(clients, list) or len(clients) == 0:
            st.warning("No federated metrics available")
        else:
            df = pd.DataFrame(clients)
            st.dataframe(df, use_container_width=True)

# ================= PAGE: CLIENT-WISE =================
elif page == "Client-wise Performance":
    st.title("📈 Client-wise Accuracy & Loss")

    res = safe_get(f"{API_BASE}/federated/metrics")

    if not res:
        st.error("❌ Backend not reachable")
    else:
        data = safe_json(res)
        clients = data.get("clients", [])

        if not isinstance(clients, list) or len(clients) == 0:
            st.warning("No client data")
        else:
            df = pd.DataFrame(clients)

            if {"client", "accuracy", "loss"}.issubset(df.columns):
                st.bar_chart(
                    df.set_index("client")[["accuracy", "loss"]]
                )
            else:
                st.warning("Client metrics format mismatch")

# ================= PAGE: CENTRAL VS FEDERATED =================
elif page == "Central vs Federated":
    st.title("⚖️ Central vs Federated Comparison")

    res = safe_get(f"{API_BASE}/compare/central-vs-federated")

    if not res:
        st.error("❌ Backend not reachable")
    else:
        data = safe_json(res)

        central = data.get("central_accuracy", None)
        federated = data.get("federated_accuracy", None)

        if central is None or federated is None:
            st.warning("Comparison data not available")
        else:
            df = pd.DataFrame({
                "Model": ["Central", "Federated"],
                "Accuracy": [central, federated]
            })
            st.bar_chart(df.set_index("Model"))
