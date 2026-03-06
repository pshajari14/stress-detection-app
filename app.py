import streamlit as st
import joblib
import numpy as np
import pandas as pd

model = joblib.load("stress_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("AI Stress Detection System")

sleep_time = st.number_input("Sleep Time (hours)")
wake_time = st.number_input("Wake Time (hour)")
screen_time = st.number_input("Screen Time (hours)")
heart_rate = st.number_input("Heart Rate")
physical_activity = st.number_input("Physical Activity (1-5)")
work_hours = st.number_input("Work Hours")
study_hours = st.number_input("Study Hours")
social_interaction = st.number_input("Social Interaction (1-5)")
caffeine = st.number_input("Caffeine Intake (cups)")
exercise = st.number_input("Exercise Hours")
water = st.number_input("Water Intake (liters)")
diet = st.number_input("Diet Quality (1-5)")
anxiety = st.number_input("Anxiety Level")
depression = st.number_input("Depression Level")
bp = st.number_input("Blood Pressure")
age = st.number_input("Age")
sleep_quality = st.number_input("Sleep Quality (1-5)")

if st.button("Predict Stress"):

    data = np.array([[sleep_time, wake_time, screen_time, heart_rate,
                      physical_activity, work_hours, study_hours,
                      social_interaction, caffeine, exercise, water,
                      diet, anxiety, depression, bp, age, sleep_quality]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction == 0:
        st.success("Low Stress")
        st.write("Maintain your healthy lifestyle.")

    elif prediction == 1:
        st.warning("Moderate Stress")
        st.write("Try meditation and reduce workload.")

    else:
        st.error("High Stress")
        st.write("Take proper rest and consult a professional.")

    chart_data = {
        "Sleep Time": sleep_time,
        "Screen Time": screen_time,
        "Work Hours": work_hours,
        "Study Hours": study_hours,
        "Exercise": exercise
    }

    df = pd.DataFrame(list(chart_data.items()), columns=["Feature","Value"])

    st.bar_chart(df.set_index("Feature"))

    report = f"""
    Stress Report

    Sleep Time: {sleep_time}
    Screen Time: {screen_time}
    Work Hours: {work_hours}
    Study Hours: {study_hours}

    Stress Level: {prediction}
    """

    st.download_button("Download Report", report)