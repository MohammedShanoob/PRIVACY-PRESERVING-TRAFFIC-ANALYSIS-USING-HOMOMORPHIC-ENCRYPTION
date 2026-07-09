import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np
import matplotlib.pyplot as plt

from fhe_utils import create_context, encrypt_vector, decrypt_vector


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Encrypted IDS Dashboard",
    page_icon="🔐",
    layout="wide"
)

# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH   = os.path.join(BASE_DIR, "models", "final_ids_model.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "models", "feature_names.pkl")

# --------------------------------------------------
# Load Model
# --------------------------------------------------

if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURE_PATH):
    st.error("Model files not found inside 'models' folder.")
    st.stop()

model         = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURE_PATH)

context = create_context()

# --------------------------------------------------
# UI Styling
# --------------------------------------------------

st.markdown("""
<style>
body { background-color: #0e1117; }
h1, h2, h3 { color: #00d4ff; }
.stButton>button {
    background-color: #00d4ff;
    color: black;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Title
# --------------------------------------------------

st.title("🔐 Privacy Preserving Intrusion Detection System")

st.write(
    "Machine Learning based Intrusion Detection with Homomorphic Encryption. "
    "This dashboard analyzes encrypted network traffic to detect malicious activity."
)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.header("System Info")
st.sidebar.success("Model: Random Forest IDS")
st.sidebar.info("Encryption: CKKS")
st.sidebar.info("Library: TenSEAL")

# --------------------------------------------------
# Tabs
# --------------------------------------------------

tab1, tab2 = st.tabs(["Single Traffic Detection", "CSV Dataset Detection"])


# ==================================================
# SINGLE TRAFFIC DETECTION
# ==================================================

with tab1:

    st.subheader("Enter Traffic Features")

    inputs = []
    cols   = st.columns(3)

    for i, feature in enumerate(feature_names[:9]):
        with cols[i % 3]:
            val = st.number_input(feature, value=0.0)
            inputs.append(val)

    if st.button("Run Encrypted Detection"):

        feature_vector = inputs + [0.0] * (len(feature_names) - len(inputs))

        encrypted_vector = encrypt_vector(context, feature_vector)
        decrypted_vector = decrypt_vector(encrypted_vector)

        sample_df  = pd.DataFrame([decrypted_vector], columns=feature_names)
        prediction = model.predict(sample_df)[0]
        confidence = float(np.max(model.predict_proba(sample_df)))

        st.subheader("Detection Result")

        if prediction != "BENIGN":
            st.error(f"⚠️ Attack Detected: {prediction}")
        else:
            st.success("✅ Traffic is Normal (BENIGN)")

        st.write(f"Confidence Score: **{confidence:.4f}**")
        st.progress(confidence)


# ==================================================
# CSV DATASET DETECTION
# ==================================================

with tab2:

    st.subheader("Upload Network Traffic Dataset")

    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file:

        raw_df = pd.read_csv(uploaded_file)

        st.write("Dataset Preview")
        st.dataframe(raw_df.head())

        if st.button("Analyze Dataset"):

            # -----------------------------------------
            # Drop any non-numeric columns (Label etc.)
            # -----------------------------------------
            df = raw_df.copy()
            df = df.select_dtypes(include=[np.number])
            df = df.reindex(columns=feature_names, fill_value=0)

            predictions = []
            confidences = []

            progress_bar = st.progress(0)
            total        = len(df)

            for i, (_, row) in enumerate(df.iterrows()):

                raw_vals = row.values.astype(np.float64)
                raw_vals = np.nan_to_num(raw_vals, nan=0.0, posinf=1e10, neginf=-1e10)
                vector   = raw_vals.tolist()

                encrypted_vector = encrypt_vector(context, vector)
                decrypted_vector = decrypt_vector(encrypted_vector)

                sample_df = pd.DataFrame([decrypted_vector], columns=feature_names)

                pred = model.predict(sample_df)[0]
                conf = float(np.max(model.predict_proba(sample_df)))

                predictions.append(pred)
                confidences.append(conf)

                progress_bar.progress((i + 1) / total)

            # -----------------------------------------
            # Build results dataframe
            # -----------------------------------------
            results_df = raw_df.copy()
            results_df["Prediction"] = predictions
            results_df["Confidence"] = [round(c, 4) for c in confidences]

            st.success("✅ Analysis Completed")

            st.subheader("Detection Results")
            st.dataframe(results_df[["Prediction", "Confidence"]])

            # -----------------------------------------
            # Metrics
            # -----------------------------------------
            total_flows = len(results_df)
            attacks     = (results_df["Prediction"] != "BENIGN").sum()
            mean_conf   = round(float(np.mean(confidences)), 4)

            col1, col2, col3 = st.columns(3)
            col1.metric("Total Traffic Flows", total_flows)
            col2.metric("Detected Attacks",    int(attacks))
            col3.metric("Mean Confidence",     mean_conf)

            # -----------------------------------------
            # Dark-themed Bar Chart
            # -----------------------------------------
            st.subheader("Traffic Classification Distribution")

            attack_counts = results_df["Prediction"].value_counts()

            color_map = {
                "BENIGN":     "#00d4ff",
                "DDoS":       "#ff4b4b",
                "PortScan":   "#ffa500",
                "Botnet":     "#a855f7",
                "DoS":        "#f97316",
                "Web Attack": "#ec4899",
            }

            bar_colors = [
                color_map.get(label, "#888888")
                for label in attack_counts.index
            ]

            fig, ax = plt.subplots(figsize=(8, 4))
            fig.patch.set_facecolor("#0e1117")
            ax.set_facecolor("#0e1117")

            attack_counts.plot(kind="bar", ax=ax, color=bar_colors, edgecolor="none")

            ax.set_xlabel("Traffic Class",               color="#e0e0e0", fontsize=11)
            ax.set_ylabel("Number of Flows",             color="#e0e0e0", fontsize=11)
            ax.set_title("Detected Traffic Distribution", color="#00d4ff", fontsize=13)

            ax.tick_params(colors="#e0e0e0", rotation=0)
            ax.spines["bottom"].set_color("#444")
            ax.spines["left"].set_color("#444")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            for bar, val in zip(ax.patches, attack_counts.values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.05,
                    str(val),
                    ha="center", va="bottom",
                    color="#ffffff", fontsize=10
                )

            plt.tight_layout()
            st.pyplot(fig)


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown("---")
st.caption("Secure Intrusion Detection using Homomorphic Encryption with TenSEAL | NFSU Cyber Security Project")
