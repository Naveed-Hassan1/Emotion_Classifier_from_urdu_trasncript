import streamlit as st
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel

st.set_page_config(page_title="Podcast Emotion Analyzer", layout="wide")

@st.cache_resource
def load_models():
    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    xlm_model = AutoModel.from_pretrained("xlm-roberta-base")
    xlm_model.eval()

    le = joblib.load("label_encoder.pkl")
    num_classes = len(le.classes_)

    clf = nn.Sequential(
        nn.LayerNorm(768),
        nn.Linear(768, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )
    clf.load_state_dict(torch.load("best_emotion_mlp.pt", map_location="cpu"))
    clf.eval()
    return tokenizer, xlm_model, clf, le

def predict_clips(df, tokenizer, xlm_model, clf, le, batch_size=16):
    texts = df["transcript"].fillna("").astype(str).tolist()
    total = len(texts)
    all_embeddings = []

    progress_bar = st.progress(0, text="Encoding clips with XLM-RoBERTa...")

    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True
        )
        with torch.no_grad():
            outputs = xlm_model(**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            sum_embeddings = torch.sum(outputs.last_hidden_state * mask, 1)
            sum_mask = torch.clamp(mask.sum(1), min=1e-9)
            emb = (sum_embeddings / sum_mask).numpy()
            all_embeddings.append(emb)

        done = min(i + batch_size, total)
        progress_bar.progress(done / total, text=f"Processed {done}/{total} clips...")

    progress_bar.empty()
    X = torch.tensor(np.vstack(all_embeddings), dtype=torch.float32)
    with torch.no_grad():
        pred_indices = clf(X).argmax(dim=1).numpy()
    return le.inverse_transform(pred_indices)

st.title("Podcast Episode Emotion Analyzer")
st.write("Upload a transcribed podcast episode CSV (`start_s` and `transcript` required).")

tokenizer, xlm_model, clf, le = load_models()

uploaded_file = st.file_uploader("Upload Episode CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Error reading CSV file: {e}")
        st.stop()

    required_cols = {"start_s", "transcript"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        st.error(f"Missing required column(s): {', '.join(sorted(missing_cols))}. Your CSV must include at least 'start_s' and 'transcript'.")
        st.stop()

    df = df.sort_values("start_s").reset_index(drop=True)
    df["predicted_emotion"] = predict_clips(df, tokenizer, xlm_model, clf, le)

    st.success(f"Analysis complete for {len(df)} clips!")

    st.subheader("1. Per-Clip Predicted Emotions")
    display_cols = [c for c in ["segment_id", "start_s", "end_s", "transcript", "predicted_emotion"] if c in df.columns]
    st.dataframe(df[display_cols], use_container_width=True)

    csv_data = df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Predictions as CSV",
        data=csv_data,
        file_name="predicted_emotions.csv",
        mime="text/csv"
    )

    st.subheader("2. Emotion Trends Over Podcast (5-Minute Bins)")
    df["bin_5min"] = (df["start_s"] // 300).astype(int) * 5
    bin_counts = pd.crosstab(df["bin_5min"], df["predicted_emotion"], normalize="index") * 100
    bin_counts.index = [f"{m}-{m+5}m" for m in bin_counts.index]

    fig1, ax1 = plt.subplots(figsize=(10, 4))
    bin_counts.plot(kind="bar", stacked=True, ax=ax1, colormap="tab10")
    ax1.set_ylabel("Emotion Share (%)")
    ax1.set_xlabel("Podcast Time Window (5-min bins)")
    ax1.set_title("Share of Each Emotion per 5-Minute Bin")
    ax1.legend(title="Emotion", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig1)

    st.subheader("3. Per-Clip Emotion Timeline")
    emotions = sorted(df["predicted_emotion"].unique())
    emo_to_idx = {e: idx for idx, e in enumerate(emotions)}
    df["emo_idx"] = df["predicted_emotion"].map(emo_to_idx)
    df["time_min"] = df["start_s"] / 60.0

    fig2, ax2 = plt.subplots(figsize=(10, 3.5))
    ax2.step(df["time_min"], df["emo_idx"], where="post", alpha=0.4, color="gray")
    ax2.scatter(df["time_min"], df["emo_idx"], c=df["emo_idx"], cmap="tab10", s=35, zorder=3)
    ax2.set_yticks(range(len(emotions)))
    ax2.set_yticklabels(emotions)
    ax2.set_xlabel("Time (Minutes)")
    ax2.set_ylabel("Predicted Emotion")
    ax2.set_title("Per-Clip Emotion Timeline Across Episode")
    ax2.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig2)