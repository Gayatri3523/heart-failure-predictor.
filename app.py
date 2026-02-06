
import streamlit as st
import joblib
import numpy as np
import pandas as pd

# 1. Load the brain (model) and the translator (scaler)
model = joblib.load('heart_model.pkl')
scaler = joblib.load('scaler.pkl')

# 2. Page Setup
st.set_page_config(page_title="Heart Failure Predictor", layout="centered")
st.title("🏥 Heart Failure Survival Predictor")
st.write("This tool uses a Random Forest Machine Learning model to predict the probability of patient survival based on clinical vitals.")

st.divider()

# 3. Create Inputs (Matching your dataset features)
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 20, 100, 60)
    anaemia = st.selectbox("Anaemia", [0, 1], help="0: No, 1: Yes")
    cpk = st.number_input("CPK Enzyme Level", 0, 10000, 250)
    diabetes = st.selectbox("Diabetes", [0, 1])
    ef = st.slider("Ejection Fraction (%)", 10, 80, 35)
    hbp = st.selectbox("High Blood Pressure", [0, 1])

with col2:
    platelets = st.number_input("Platelets", 10000, 800000, 250000)
    creatinine = st.number_input("Serum Creatinine", 0.1, 10.0, 1.0)
    sodium = st.number_input("Serum Sodium", 100, 150, 135)
    sex = st.selectbox("Sex", [0, 1], help="0: Female, 1: Male")
    smoking = st.selectbox("Smoking", [0, 1])

st.divider()

# 4. Prediction Logic
if st.button("Calculate Survival Probability", type="primary"):
    # Arrange data
    input_data = np.array([[age, anaemia, cpk, diabetes, ef, hbp, platelets, creatinine, sodium, sex, smoking]])
    
    # Scale data
    input_scaled = scaler.transform(input_data)
    
    # Predict
    prob_death = model.predict_proba(input_scaled)[0][1]
    survival_rate = (1 - prob_death) * 100
    
    # Display Result
    st.subheader(f"Results:")
    st.metric(label="Estimated Survival Probability", value=f"{survival_rate:.2f}%")
    
    if survival_rate > 80:
        st.success("Status: High Survival Probability (Low Risk)")
    elif survival_rate > 50:
        st.warning("Status: Moderate Survival Probability (Elevated Risk)")
    else:
        st.error("Status: Low Survival Probability (Critical Risk)")

st.info("Disclaimer: This is an academic research tool and should not be used for actual clinical diagnosis.")
