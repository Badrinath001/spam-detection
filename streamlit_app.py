import streamlit as st
import requests

st.title("spam detection")

text = st.text_input("Enter a message to classify as spam or not spam:")

if st.button("Predict"):
    response = requests.post("http://localhost:8000/predict", json={"text": text})
    result = response.json()["prediction"]
    st.success(f"The message is classified as: {result}")