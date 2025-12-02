import streamlit as st
import pandas as pd
import numpy as np
import torch
import joblib
from train_cnn import VGG1D, ResNet1D

st.title(" Fraud Detection Demo (PyTorch + RF)")


model_type = st.selectbox("Chọn model", ["RandomForest", "VGG1D", "ResNet1D"])


uploaded = st.file_uploader("Upload CSV", type=["csv"])


if uploaded:
    df = pd.read_csv(uploaded)
    st.write(df.head())


    scaler = joblib.load("models/preprocessor.joblib")
    X_scaled = scaler.transform(df)


    if model_type == "RandomForest":
        model = joblib.load("models/rf_model.joblib")
        probs = model.predict_proba(X_scaled)[:, 1]


    else:
        input_dim = X_scaled.shape[1]
        if model_type == "VGG1D":
            model = VGG1D(input_dim)
            model.load_state_dict(torch.load("models/vgg.pt", map_location="cpu"))
        else:
            model = ResNet1D(input_dim)
            model.load_state_dict(torch.load("models/res.pt", map_location="cpu"))


        model.eval()
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        with torch.no_grad():
            probs = model(X_tensor).numpy().flatten()


    df['Fraud Probability'] = probs
    st.write("### Kết quả dự đoán", df)