import streamlit as st
import joblib
import numpy as np

# Set page configuration
st.set_page_config(page_title="Crop Recommendation System", page_icon="🌾", layout="centered")

# Load the trained model
model_path = r'C:/Users/abhin/OneDrive/Desktop/model/best_crop_recommendation_model.pkl'
try:
    model = joblib.load(model_path)
except FileNotFoundError:
    st.error("Model file not found. Please ensure the correct path.")
    st.stop()

# Inject custom CSS styling
st.markdown(
    """
    <style>
        /* Background and layout styling */
        .main {
            background-color: #f5f5f5;
            padding: 2rem;
            border-radius: 10px;
        }
        /* Title styling */
        .title {
            font-size: 2.5em;
            color: #4CAF50;
            font-weight: bold;
            text-align: center;
        }
        /* Subtitle styling */
        .subtitle {
            font-size: 1.25em;
            color: #555;
            text-align: center;
        }
        /* Input label styling */
        .stNumberInput label {
            font-weight: bold;
            color: #333;
        }
        /* Prediction styling */
        .prediction {
            font-size: 1.5em;
            font-weight: bold;
            color: #FF5722;
            text-align: center;
            margin-top: 20px;
        }
    </style>
    """, unsafe_allow_html=True
)

# Title and description
st.markdown("<div class='title'>🌾 Crop Recommendation System 🌱</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Enter the soil and environmental parameters to get the recommended crop:</div>", unsafe_allow_html=True)
st.write("---")

# Input fields for user features
st.markdown("#### Soil and Environmental Parameters")

col1, col2, col3 = st.columns(3)  # Create columns for better layout
with col1:
    N = st.number_input("Nitrogen (N)", min_value=0, max_value=140, value=80, help="Nitrogen content in the soil")
    K = st.number_input("Potassium (K)", min_value=0, max_value=200, value=40, help="Potassium content in the soil")
with col2:
    P = st.number_input("Phosphorus (P)", min_value=0, max_value=140, value=40, help="Phosphorus content in the soil")
    temperature = st.number_input("Temperature (°C)", min_value=0, max_value=50, value=25, help="Average temperature")
with col3:
    humidity = st.number_input("Humidity (%)", min_value=0, max_value=100, value=60, help="Relative humidity")
    ph = st.number_input("pH Level", min_value=0.0, max_value=14.0, value=6.5, help="pH level of the soil")

rainfall = st.number_input("Rainfall (mm)", min_value=0, max_value=300, value=100, help="Annual rainfall")

# Button for making predictions
if st.button("🌱 Recommend Crop"):
    # Create an array with the input values
    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    
    # Predict the recommended crop using the loaded model
    try:
        prediction = model.predict(input_data)
        st.markdown(f"<div class='prediction'>🌾 Recommended Crop: {prediction[0]}</div>", unsafe_allow_html=True)
    except Exception as e:
        st.error(f"An error occurred during prediction: {str(e)}")
