import streamlit as st
import pandas as pd
import joblib

# Title of the Streamlit app
st.title('ISPU Category Prediction App')

st.write("Enter the pollutant levels and location details to predict the ISPU category.")

# Load the saved model and label encoder
# Ensure 'xgboost_pipeline_model.pkl' and 'label_encoder.pkl' are in the same directory as this script.
model = joblib.load('xgboost_pipeline_model.pkl')
le = joblib.load('label_encoder.pkl')

# Input features from user using Streamlit widgets
# Numerical features
pm_10 = st.number_input('PM10 (ug/m3)', min_value=0, max_value=200, value=50)
pm_duakomalima = st.number_input('PM2.5 (ug/m3)', min_value=0, max_value=300, value=80)
so2 = st.number_input('SO2 (ug/m3)', min_value=0, max_value=100, value=40)
co = st.number_input('CO (ppm)', min_value=0, max_value=60, value=15)
o3 = st.number_input('O3 (ug/m3)', min_value=0, max_value=200, value=60)
no2 = st.number_input('NO2 (ug/m3)', min_value=0, max_value=100, value=30)

# Date-related features (for month and day of week)
selected_date = st.date_input('Date of Measurement', value=pd.to_datetime('2022-06-09')) # Default to a valid date
bulan = selected_date.month
hari_dalam_minggu = selected_date.weekday() # Monday=0, Sunday=6

# Categorical features
lokasi_spku = st.selectbox('Location (DKI Jakarta)', ['DKI1', 'DKI2', 'DKI3', 'DKI4', 'DKI5', '0'])

# Create a DataFrame for prediction
input_data = pd.DataFrame([{
    'pm_10': pm_10,
    'pm_duakomalima': pm_duakomalima,
    'so2': so2,
    'co': co,
    'o3': o3,
    'no2': no2,
    'bulan': bulan,
    'hari_dalam_minggu': hari_dalam_minggu,
    'lokasi_spku': str(lokasi_spku) # Ensure it's string type for the preprocessor
}])

# Button to trigger prediction
if st.button('Predict ISPU Category'):
    # Make prediction
    prediction_encoded = model.predict(input_data)
    prediction_category = le.inverse_transform(prediction_encoded)

    st.success(f"The predicted ISPU Category is: **{prediction_category[0]}**")