import streamlit as st
import joblib

# Load the trained model
model = joblib.load('model.pkl')

st.title('Salary Prediction Based on Experience')

st.write('Use the slider to select years of experience and get a salary prediction.')

# Slider for experience
experience = st.slider('Years of Experience', min_value=0, max_value=20, value=5, step=1)

# Predict salary
prediction = model.predict([[experience]])[0]

st.write(f'Predicted Salary: ${prediction:.2f}')