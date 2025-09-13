import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# Load trained kNN model
model = joblib.load('knn_model.joblib')

st.title('House Price Prediction (kNN)')

# Example feature input (replace with your actual features)
area = st.number_input('Area (sq ft)', min_value=0)
bedrooms = st.number_input('Number of Bedrooms', min_value=0)
bathrooms = st.number_input('Number of Bathrooms', min_value=0)
location = st.selectbox('Location', ['Location1', 'Location2', 'Location3'])  # Replace with actual locations

# Prepare input for prediction
input_dict = {
    'Area': area,
    'Bedrooms': bedrooms,
    'Bathrooms': bathrooms,
    'Location': location
}
input_df = pd.DataFrame([input_dict])
input_df = pd.get_dummies(input_df)
input_scaled = input_df.values

if st.button('Predict Price'):
    prediction = model.predict(input_scaled)
    st.success(f'Predicted House Price: {prediction[0]:,.2f}')

st.write('Note: Update feature fields and preprocessing to match your dataset.')
