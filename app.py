
import streamlit as st
import pandas as pd
import joblib

# Load trained model

saved_data = joblib.load("model.pkl")

model = saved_data["model"]
features = saved_data["features"]

# Application title

st.title("Credit Card Fraud Detection")

st.write(
    "Enter transaction information "
    "to check the model's prediction."
)

st.warning(
    "This is an educational ML demonstration, "
    "not a production fraud detection system."
)

# Input fields

st.subheader("Transaction Details")

time = st.number_input(
    "Transaction Time",
    min_value=0.0,
    value=1000.0
)

amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=100.0
)

# Inputs for anonymised features

st.subheader("Transaction Features")

values = {}

for feature in features:

    if feature not in ["Time", "Amount"]:

        values[feature] = st.number_input(
            feature,
            value=0.0,
            format="%.6f"
        )

# Prediction

if st.button("Check Transaction"):

    values["Time"] = time
    values["Amount"] = amount

    input_df = pd.DataFrame(
        [[values[col] for col in features]],
        columns=features
    )

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Fraud Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:

        st.error("Potential Fraudulent Transaction")

    else:

        st.success("Transaction Classified as Legitimate")
