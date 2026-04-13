import streamlit as st
from utils import extract_text_from_pdf
from model import predict_resume

st.set_page_config(page_title="AI Resume Screening System", layout="centered")

st.title("📄 AI Resume Screening System")
st.write("Upload your resume (PDF or TXT) and get the predicted job role.")

uploaded_file = st.file_uploader("Upload Resume", type=["pdf", "txt"])

if uploaded_file is not None:
    if uploaded_file.type == "application/pdf":
        text = extract_text_from_pdf(uploaded_file)
    else:
        text = uploaded_file.read().decode("utf-8")

    if text.strip() == "":
        st.error("⚠️ Could not extract text from file.")
    else:
        st.subheader("📃 Extracted Resume Text")
        st.text_area("Resume Content", text, height=250)

        if st.button("🔍 Predict Job Role"):
            prediction, confidence = predict_resume(text)

            st.success(f"🎯 Predicted Role: {prediction}")
            st.info(f"📊 Confidence: {confidence * 100:.2f}%")
            