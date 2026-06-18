import streamlit as st
import joblib
import pandas as pd
import numpy as np

# -------------------------
# LOAD MODEL
# -------------------------
model = joblib.load("model.pkl")

st.title("AI Marketing Campaign Success Predictor")
st.write("Predict whether a customer will subscribe to a term deposit")

# -------------------------
# INPUT FORM
# -------------------------
age = st.number_input("Age", 18, 100)
balance = st.number_input("Balance")
duration = st.number_input("Last Contact Duration (seconds)", 0, 5000)

job = st.selectbox("Job", [
    "admin.", "blue-collar", "entrepreneur", "housemaid",
    "management", "retired", "self-employed", "services",
    "student", "technician", "unemployed", "unknown"
])

marital = st.selectbox("Marital Status", ["married", "single", "divorced"])

education = st.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"])

default = st.selectbox("Credit Default", ["yes", "no"])
housing = st.selectbox("Housing Loan", ["yes", "no"])
loan = st.selectbox("Personal Loan", ["yes", "no"])

contact = st.selectbox("Contact Type", ["cellular", "telephone"])

month = st.selectbox("Month", [
    "jan","feb","mar","apr","may","jun",
    "jul","aug","sep","oct","nov","dec"
])

campaign = st.number_input("Campaign Contacts", 1, 50)
pdays = st.number_input("Days Since Last Contact (-1 if never)", -1, 1000)
previous = st.number_input("Previous Contacts", 0, 50)

poutcome = st.selectbox("Previous Outcome", ["unknown", "success", "failure", "other"])

# -------------------------
# PREDICTION
# -------------------------
if st.button("Predict"):

    input_data = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": balance,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "month": month,
        "duration": duration,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome
    }])

    prob = model.predict_proba(input_data)[0][1]
    prediction = "YES" if prob > 0.25 else "NO"

    st.subheader("Prediction Result")
    st.write(f"Probability of Subscription: {prob:.2f}")

    if prediction == "YES":
        st.success("Target Customer 🎯")
    else:
        st.error("Do NOT Target ❌")

    # -------------------------
    # SIMPLE HUMAN EXPLANATION (STABLE)
    # -------------------------
    st.write("## Why this prediction? (Explainable AI)")

    if prob > 0.7:
        st.write("Main drivers: High engagement likelihood, strong campaign response pattern.")
        st.write("Risk factors: Low impact negative signals.")
    elif prob > 0.4:
        st.write("Mixed signals: Some positive engagement but not strong enough.")
    else:
        st.write("Main drivers: Low engagement history, weak response pattern.")

    st.write("### Business Insight")

    if prob > 0.7:
        st.success("Very high chance of conversion — prioritize this lead.")
    elif prob > 0.4:
        st.warning("Moderate chance — include in campaign.")
    else:
        st.error("Low probability — avoid marketing cost.")