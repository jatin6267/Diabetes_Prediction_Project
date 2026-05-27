import streamlit as st
import pandas as pd
import joblib

# Load saved files
model = joblib.load("model/diabetes_model.pkl")
scaler = joblib.load("model/scaler.pkl")
columns = joblib.load("model/columns.pkl")

# Title
st.title("Diabetes Prediction System")

# Inputs
age = st.number_input("Age", 1, 100)

glucose = st.number_input("Glucose")
bp = st.number_input("Blood Pressure")
skin = st.number_input("Skin Thickness")
insulin = st.number_input("Insulin")
bmi = st.number_input("BMI")
cholesterol = st.number_input("Cholesterol")
dpf = st.number_input("Diabetes Pedigree Function")

gender = st.selectbox("Gender", ["Male", "Female"])

activity = st.selectbox(
    "Physical Activity",
    ["Low", "Moderate", "High"]
)

smoking = st.selectbox(
    "Smoking Status",
    ["Never", "Former", "Current"]
)

alcohol = st.selectbox(
    "Alcohol Intake",
    ["Regular", "Occasional", "Unknown"]
)

family = st.selectbox(
    "Family History",
    ["Yes", "No"]
)

hyper = st.selectbox(
    "Hypertension",
    ["Yes", "No"]
)

# Predict button
if st.button("Predict"):

    input_dict = {

        'Age': age,
        'Glucose': glucose,
        'Blood Pressure': bp,
        'Skin Thickness': skin,
        'Insulin': insulin,
        'BMI': bmi,
        'Cholesterol': cholesterol,
        'Diabetes Pedigree Function': dpf,

        'Gender_Male': 1 if gender == 'Male' else 0,

        'Physical Activity_Low':
            1 if activity == 'Low' else 0,

        'Physical Activity_Moderate':
            1 if activity == 'Moderate' else 0,

        'Smoking Status_Former':
            1 if smoking == 'Former' else 0,

        'Smoking Status_Never':
            1 if smoking == 'Never' else 0,

        'Alcohol Intake_Regular':
            1 if alcohol == 'Regular' else 0,

        'Alcohol Intake_Unknown':
            1 if alcohol == 'Unknown' else 0,

        'Family History_Yes':
            1 if family == 'Yes' else 0,

        'Hypertension_Yes':
            1 if hyper == 'Yes' else 0
    }

    # Convert into dataframe
    input_df = pd.DataFrame([input_dict])

    # Match training columns
    input_df = input_df.reindex(
        columns=columns,
        fill_value=0
    )

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(input_scaled)

    # Result
    if prediction[0] == 1:
        st.error("Person is Diabetic")
    else:
        st.success("Person is Non-Diabetic")