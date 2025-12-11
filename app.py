
import streamlit as st
import pandas as pd
import json
import pickle

st.set_page_config(layout="wide")
st.title('Housing Finance Prediction App - Random Forest Model')

# --- Load Model ---
try:
    with open('model.pkl', 'rb') as file:
        model = pickle.load(file)
    st.sidebar.success('Model (model.pkl) loaded successfully!')
except Exception as e:
    st.sidebar.error(f'Error loading model.pkl: {e}')
    model = None

# --- Load Sample Data ---
try:
    with open('data.json', 'r') as file:
        sample_data = json.load(file)
    st.sidebar.success('Sample data (data.json) loaded successfully!')
except Exception as e:
    st.sidebar.error(f'Error loading data.json: {e}')
    sample_data = None

# --- Display Sample Data ---
st.header('Sample Data from data.json (for prediction input)')
if sample_data:
    st.json(sample_data)
else:
    st.write('No sample data to display.')

# --- Prediction Section ---
st.header('Make a Prediction')

if model and sample_data:
    # Define the expected features for the Random Forest model, in the order they were trained
    expected_features = ['MarVal', 'IAR', 'LTV', 'Tier_2', 'Tier_3', 'Accommodation_Class_Non_Rented', 'Accommodation_Class_Rented', 'Employer_Type_Business']
    
    # Convert sample_data to DataFrame for prediction
    # Ensure input_df has all expected features in the correct order
    input_df = pd.DataFrame([sample_data])
    
    # Check for missing features or extra features
    current_features = set(input_df.columns)
    required_features = set(expected_features)
    
    missing_features = list(required_features - current_features)
    extra_features = list(current_features - required_features)
    
    if missing_features:
        st.error(f"Error: Missing features in data.json for prediction: {', '.join(missing_features)}. Please ensure all expected features are present.")
        input_df = None
    elif extra_features:
        st.warning(f"Warning: Extra features in data.json not used by the model: {', '.join(extra_features)}. Only relevant features will be used.")
        input_df = input_df[expected_features] # Filter to only expected features
    else:
        input_df = input_df[expected_features] # Ensure correct order

    if input_df is not None and st.button('Predict Decision using Random Forest Model'):
        try:
            prediction = model.predict(input_df)
            prediction_proba = model.predict_proba(input_df)

            st.subheader('Prediction Result:')
            if prediction[0] == 1:
                st.success('Decision: Approved')
            else:
                st.warning('Decision: Denied')
            
            st.write(f'Prediction Probability (Class 0 - Denied, Class 1 - Approved): {prediction_proba[0]}')

        except Exception as e:
            st.error(f'Error during prediction: {e}. Please check your model and data format.')
    
else:
    st.warning('Model or sample data not loaded, or features are incomplete/incorrect. Cannot make predictions.')
