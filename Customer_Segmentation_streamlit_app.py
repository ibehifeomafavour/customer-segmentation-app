import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Segmentation App", layout="wide")
st.title("Customer Segmentation Predictor")
st.write("Enter customer details to predict their segment using your saved scaler, PCA, and K-Means model.")


@st.cache_resource
def load_artifacts():
    with open("scaler.pkl", "rb") as f:
        scaler = joblib.load(f)
    with open("pca_model.pkl", "rb") as f:
        pca = joblib.load(f)
    # Update the filename below if yours is named 'kmean_model.pkl'
    with open("kmeans_model.pkl", "rb") as f:
        kmeans = joblib.load(f)
    with open("segment_names.pkl", "rb") as f:
        segment_names = joblib.load(f)
    return scaler, pca, kmeans, segment_names


@st.cache_data
def load_data():
    return pd.read_csv("Mall_Customers.csv")


scaler, pca, kmeans, segment_names = load_artifacts()
df = load_data()

# Sidebar inputs (adjust min/max/defaults if your features differ)
st.sidebar.header("Customer Input")

gender_option = st.sidebar.selectbox("Gender", ["Male", "Female"])
age = st.sidebar.slider("Age", min_value=18, max_value=80, value=30)
annual_income = st.sidebar.number_input(
    "Annual Income (k$)", min_value=10, max_value=200, value=60
)
spending_score = st.sidebar.slider(
    "Spending Score (1-100)", min_value=1, max_value=100, value=50
)

# Encode gender the same way you did during training (e.g., Male=1, Female=0)
gender_encoded = 1 if gender_option == "Male" else 0

# Build feature dataframe matching training columns
# Note: If you trained scaler/PCA on only a subset of columns (like Annual Income & Spending Score),
# keep only those exact columns in the exact same order.
input_df = pd.DataFrame(
    {
        "Gender": [gender_encoded],
        "Age": [age],
        "Annual Income (k$)": [annual_income],
        "Spending Score (1-100)": [spending_score],
    }
)

# Align columns to what the scaler expects, if feature_names_in_ is available
if hasattr(scaler, "feature_names_in_"):
    missing_cols = [c for c in scaler.feature_names_in_ if c not in input_df.columns]
    if missing_cols:
        st.error(f"Missing columns expected by scaler: {missing_cols}")
        st.stop()
    input_for_scaler = input_df[scaler.feature_names_in_]
else:
    input_for_scaler = input_df

if st.button("Predict Segment"):
    scaled_data = scaler.transform(input_for_scaler)
    pca_data = pca.transform(scaled_data)
    cluster_id = int(kmeans.predict(scaled_data)[0])

    # Handle segment_names whether it is a dict, list, or Series
    if isinstance(segment_names, dict):
        label = segment_names.get(cluster_id, f"Cluster {cluster_id}")
    elif isinstance(segment_names, (list, tuple, np.ndarray, pd.Series)):
        label = segment_names[cluster_id] if cluster_id < len(segment_names) else f"Cluster {cluster_id}"
    else:
        label = str(segment_names)

    st.success(f"*Predicted Segment:* {label} (Cluster {cluster_id})")

with st.expander("Preview Mall_Customers.csv"):
    st.dataframe(df.head(10))