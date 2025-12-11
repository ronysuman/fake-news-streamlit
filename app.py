
import streamlit as st
import numpy as np
from inference_pipeline import predict_label

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.title("📰 Fake News Detection System")
st.write("Enter any news article or headline below. The AI model will predict whether it is **Fake** or **Real**.")

user_input = st.text_area("Input News Text", height=200)

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        result = predict_label(user_input)
        label = result["prediction"]
        confidence = result["confidence"]
        probs = result["probabilities"]

        lbl = "Real News ✅" if label == 0 else "Fake News ⚠️"
        col = "green" if label == 0 else "red"

        st.markdown(f"### Prediction: <span style='color:{col}; font-weight:bold;'>{lbl}</span>", unsafe_allow_html=True)
        st.progress(confidence)

        st.write("### Confidence Scores")
        st.json({
            "Real News Probability": float(probs[0]),
            "Fake News Probability": float(probs[1])
        })

        st.write("---")
        st.write("Model: DistilBERT (Fine-tuned)")
        st.write("This tool is part of your Big Data & AI Final Project.")

st.write("---")
st.caption("Developed for Big Data & AI — Fake News Detection Project")
