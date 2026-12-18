import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Student Pass/Fail Predictor", page_icon="🎓")
st.title("🎓 Student Pass/Fail Predictor")
st.write("K-Nearest Neighbors (KNN) model")

MODEL_PATH = Path(__file__).parent / "student_knn_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model load nahi ho saka: {e}")
    st.stop()

st.subheader("Enter Student Details")
study_hours = st.number_input(
    "Study Hours", min_value=0.0, max_value=24.0, value=6.0, step=0.5
)
previous_score = st.number_input(
    "Previous Exam Score", min_value=0.0, max_value=100.0, value=75.0, step=1.0
)

if st.button("Predict Result"):
    student = pd.DataFrame({
        "Study Hours": [study_hours],
        "Previous Exam Score": [previous_score]
    })
    prediction = int(model.predict(student)[0])

    if prediction == 1:
        st.success("Prediction: PASS")
    elif prediction == 0:
        st.error("Prediction: FAIL")
    else:
        st.info(f"Prediction: {prediction}")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(student)[0]
        classes = model.classes_
        st.write("Prediction probabilities:")
        for label, probability in zip(classes, probabilities):
            result_name = "Pass" if int(label) == 1 else "Fail" if int(label) == 0 else str(label)
            st.write(f"{result_name}: {probability:.1%}")

st.divider()
st.caption("Model: KNN with k=5 and StandardScaler. Predictions depend on the training dataset.")
