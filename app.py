import streamlit as st
import pandas as pd

try:
    import joblib
except ImportError:
    import pickle
    import types

    def _pickle_load(path):
        with open(path, "rb") as file:
            return pickle.load(file)

    joblib = types.SimpleNamespace(load=_pickle_load)

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Student Exam Score Predictor",
    page_icon="🎓",
    layout="centered"
)

# -------------------------------
# Custom CSS
# -------------------------------
st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #1e3a8a;
}

.sub-title {
    text-align: center;
    color: #64748b;
    margin-bottom: 25px;
}

.prediction-box {
    background: linear-gradient(135deg,#2563eb,#7c3aed);
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    color: white;
    font-size: 28px;
    font-weight: bold;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(135deg,#2563eb,#7c3aed);
    color: white;
    font-size: 18px;
    border-radius: 12px;
    height: 3.2em;
    border: none;
}

.stButton > button:hover {
    background: linear-gradient(135deg,#1d4ed8,#6d28d9);
}

.footer {
    text-align:center;
    color: gray;
    padding-top:20px;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# Load Model
# -------------------------------
try:
    saved_model = joblib.load("knn_model.pkl")
except FileNotFoundError:
    st.error("Model file `knn_model.pkl` was not found. Please ensure it exists in the app folder.")
    st.stop()
except Exception as exc:
    st.error(f"Failed to load the model: {exc}")
    st.stop()

if isinstance(saved_model, dict):
    model = saved_model.get("model", saved_model.get("estimator", saved_model))
elif hasattr(saved_model, "predict"):
    model = saved_model
else:
    st.error("Loaded object is not a valid model. Please check the `knn_model.pkl` file.")
    st.stop()


def get_model_feature_names(estimator):
    if hasattr(estimator, "feature_names_in_"):
        return list(estimator.feature_names_in_)
    if hasattr(estimator, "named_steps"):
        for _, step in estimator.named_steps.items():
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)
    if hasattr(estimator, "steps"):
        for _, step in estimator.steps:
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)
    return None

# -------------------------------
# Header
# -------------------------------
st.markdown(
    '<div class="main-title">🎓 Student Exam Score Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Predict student performance using Machine Learning</div>',
    unsafe_allow_html=True
)

# -------------------------------
# Sidebar
# -------------------------------
with st.sidebar:
    st.image(
        "https://cdn-icons-png.flaticon.com/512/3135/3135755.png",
        width=120
    )

    st.header("📖 About")

    st.write("""
    This application predicts a student's exam score based on:

    - 📚 Hours Studied
    - 📅 Attendance Percentage
    - 😴 Sleep Hours
    - 🏆 Previous Exam Score

    Model Used:
    **K-Nearest Neighbors Regressor**
    """)

# -------------------------------
# Input Section
# -------------------------------
st.subheader("📝 Student Information")

col1, col2 = st.columns(2)

with col1:
    hours_studied = st.number_input(
        "📚 Hours Studied",
        min_value=0.0,
        max_value=24.0,
        value=5.0
    )

    sleep_hours = st.number_input(
        "😴 Sleep Hours",
        min_value=0.0,
        max_value=24.0,
        value=7.0
    )

with col2:
    attendance_percent = st.number_input(
        "📅 Attendance Percentage",
        min_value=0.0,
        max_value=100.0,
        value=80.0
    )

    previous_scores = st.number_input(
        "🏆 Previous Exam Score",
        min_value=0.0,
        max_value=100.0,
        value=75.0
    )

st.write("")

# -------------------------------
# Prediction
# -------------------------------
if st.button("🚀 Predict Exam Score"):

    input_data = pd.DataFrame({
        "hours_studied": [hours_studied],
        "attendance_percent": [attendance_percent],
        "sleep_hours": [sleep_hours],
        "previous_scores": [previous_scores]
    })

    feature_order = get_model_feature_names(model)
    if feature_order is not None:
        missing = [f for f in feature_order if f not in input_data.columns]
        if missing:
            st.error("Missing expected feature values: " + ", ".join(missing))
            st.stop()
        input_data = input_data[feature_order]

    prediction = model.predict(input_data)
    try:
        prediction_value = float(prediction.item())
    except Exception:
        prediction_value = float(prediction[0])

    st.markdown(
        f"""
        <div class="prediction-box">
            🎯 Predicted Score<br>
            {prediction_value:.2f}
        </div>
        """,
        unsafe_allow_html=True
    )

    if prediction_value >= 85:
        st.success("🌟 Excellent Performance Expected!")
    elif prediction_value >= 70:
        st.info("👍 Good Performance Expected!")
    elif prediction_value >= 50:
        st.warning("⚠️ Average Performance Expected!")
    else:
        st.error("📉 Needs More Preparation!")

    st.balloons()

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")

st.markdown(
    """
    <div class="footer">
        Built with ❤️ using Streamlit & Scikit-Learn
    </div>
    """,
    unsafe_allow_html=True
)