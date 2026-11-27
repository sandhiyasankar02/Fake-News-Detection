import streamlit as st
import google.generativeai as genai

# Configure Gemini API
genai.configure(api_key="AIzaSyAKlMBU1pgqNcUkQobEXhI2R5xdemcRkz4b")

# Load model
model = genai.GenerativeModel("gemini-1.5-flash")

# UI
st.title("AI Fake News Verification System")

news = st.text_area("Enter News")

if st.button("Verify News"):

    if news.strip() == "":
        st.warning("Please enter news text.")

    else:

        prompt = f"""
        Analyze the following news and determine whether it is:
        REAL, FAKE, MISLEADING, or UNVERIFIED.

        Give:
        1. Classification
        2. Reason
        3. Confidence percentage

        News:
        {news}
        """

        response = model.generate_content(prompt)

        st.subheader("AI Analysis")

        st.write(response.text)