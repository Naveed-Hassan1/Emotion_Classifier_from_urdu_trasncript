import streamlit as st
import joblib
import torch
from transformers import AutoTokenizer, AutoModel

st.set_page_config(page_title="Emotion Classifier", layout="centered")

@st.cache_resource
def load_models():
    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    xlm_model = AutoModel.from_pretrained("xlm-roberta-base")
    xlm_model.eval()
    scaler = joblib.load("scaler.pkl")
    model = joblib.load("emotion_model.pkl")
    return tokenizer, xlm_model, scaler, model

def predict_emotion(text, tokenizer, xlm_model, scaler, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
    with torch.no_grad():
        emb = xlm_model(**inputs).last_hidden_state.mean(dim=1).numpy()
    scaled_emb = scaler.transform(emb)
    return model.predict(scaled_emb)[0]

st.title("Dialogue Emotion Classifier")

tokenizer, xlm_model, scaler, model = load_models()
user_text = st.text_area("Dialogue likhein:", height=120)

if st.button("Predict"):
    if user_text.strip():
        emotion = predict_emotion(user_text, tokenizer, xlm_model, scaler, model)
        st.success(f"Predicted Emotion: **{emotion}**")
    else:
        st.warning("Pehle koi text likhein.")