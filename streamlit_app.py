# streamlit_app.py

import streamlit as st
import requests

st.set_page_config(page_title="Text Simplifier", layout="centered")

st.title("📝 Text Simplification")

# Input textbox
user_input = st.text_area(
    "Enter text to simplify:",
    placeholder="Type or paste your text here...",
    height=150
)

# Simplify button
if st.button("Simplify"):
    if not user_input.strip():
        st.warning("Please enter some text to simplify.")
    else:
        with st.spinner("Simplifying..."):
            try:
                response = requests.post(
                    "http://localhost:8000/simplify",
                    json={"text": user_input},
                    timeout=30
                )
                if response.status_code == 200:
                    simplified_text = response.json().get("simplified", "")
                    st.success("✅ Simplification Complete")
                    st.markdown(
                        f'<div style="padding: 10px; border-radius: 8px; background-color:#f0f2f6; color:#111; font-size:16px;">{simplified_text}</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.error(f"Error: {response.status_code} - {response.text}")
            except requests.exceptions.RequestException as e:
                st.error(f"Request failed: {e}")
