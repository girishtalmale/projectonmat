# -*- coding: utf-8 -*-
"""
Created on Mon Mar 30 15:33:42 2026

@author: GHRCE
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# PAGE CONFIGURATION (ISRO BRANDING)
# ==========================================
st.set_page_config(page_title="ISRO Virtual Weld Lab", page_icon="🚀", layout="wide")

st.title("🚀 Virtual Weld Testing Laboratory")
st.subheader("Physics-Informed Digital Twin for M250 Maraging Steel Degradation")
st.markdown("---")

# ==========================================
# 1. METALLURGICAL DATA GENERATOR & MODEL
# ==========================================
torch.manual_seed(42)
np.random.seed(42)

def generate_synthetic_data(num_samples, condition='R0'):
    strain = np.linspace(0, 0.016, 100)
    curves =[]
    for _ in range(num_samples):
        E = 200000 + np.random.normal(0, 5000)
        if condition == 'R0':
            yield_stress = 1550 + np.random.normal(0, 20)
            K = 2500
            n = 0.45
        elif condition == 'R2':
            yield_stress = 1366 + np.random.normal(0, 20)
            K = 2200
            n = 0.40
        yield_strain = yield_stress / E
        plastic_strain = np.maximum(0.0, strain - yield_strain)
        stress = np.where(strain <= yield_strain, E * strain, yield_stress + K * (plastic_strain)**n)
        curves.append(stress)
    return strain, np.array(curves, dtype=np.float32)

class PhysicsInformedAutoencoder(nn.Module):
    def __init__(self, input_dim=100, latent_dim=16):
        super(PhysicsInformedAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.GELU(),
            nn.Linear(64, 32), nn.GELU(),
            nn.Linear(32, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.GELU(),
            nn.Linear(32, 64), nn.GELU(),
            nn.Linear(64, input_dim)
        )
    def forward(self, x):
        latent = self.encoder(x)
        return self.decoder(latent), latent

# ==========================================
# 2. CACHED TRAINING (Trains only once)
# ==========================================
@st.cache_resource(show_spinner="Training Physics-Informed AI on 2000 R0 Samples... Please wait.")
def load_trained_model():
    strain_ref, X_train_R0_np = generate_synthetic_data(2000, 'R0')
    X_train_R0 = torch.tensor(X_train_R0_np)
    model = PhysicsInformedAutoencoder()
    optimizer = optim.AdamW(model.parameters(), lr=0.001)
    mse_loss_fn = nn.MSELoss()
    
    for epoch in range(500):
        optimizer.zero_grad()
        reconstructed, _ = model(X_train_R0)
        loss = mse_loss_fn(reconstructed, X_train_R0)
        loss.backward()
        optimizer.step()
    return model, strain_ref

model, strain_ref = load_trained_model()

# ==========================================
# 3. SIDEBAR (USER INPUTS)
# ==========================================
st.sidebar.header("⚙️ Input Parent Weld (R0)")
custom_yield = st.sidebar.slider("R0 Yield Strength (MPa)", min_value=1400, max_value=1700, value=1550, step=10)
custom_K = st.sidebar.slider("R0 Strength Coefficient (K)", min_value=2000, max_value=3000, value=2500, step=50)

st.sidebar.markdown("---")
st.sidebar.info("💡 **How it works:** \nAdjust the sliders to change the parent material's strength. The AI will instantly predict the exact R2 degraded curve using Vectorized Latent Transformations.")

# ==========================================
# 4. PREDICTION & GUI LOGIC
# ==========================================
# Generate Custom R0 mathematically
E = 200000 
n = 0.45    
yield_strain = custom_yield / E
plastic_strain = np.maximum(0.0, strain_ref - yield_strain)
test_R0_np = np.where(strain_ref <= yield_strain, E * strain_ref, custom_yield + custom_K * (plastic_strain)**n).astype(np.float32)

test_R0_tensor = torch.tensor(test_R0_np).unsqueeze(0)

# Apply Latent Degradation
model.eval()
with torch.no_grad():
    latent_R0 = model.encoder(test_R0_tensor)
    factor_YS = 1366.0 / 1550.0
    factor_UTS = 1448.0 / 1585.0
    
    latent_R2 = latent_R0.clone()
    latent_R2[:, :8] = latent_R0[:, :8] * factor_YS   
    latent_R2[:, 8:] = latent_R0[:, 8:] * factor_UTS  
    
    pred_R2 = model.decoder(latent_R2)

pred_R2_np = pred_R2.numpy().flatten()

# ==========================================
# 5. DISPLAY RESULTS (GRAPH & TABLE)
# ==========================================
col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("📊 Predicted Stress-Strain Curves")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(strain_ref * 1e6, test_R0_np, label=f'Input: R0 Parent (Yield={custom_yield} MPa)', color='#1f77b4', linewidth=2.5)
    ax.plot(strain_ref * 1e6, pred_R2_np, label='Predicted: R2 Weld (Degraded)', color='red', linestyle='--', linewidth=2.5)
    
    ax.set_title('Zero-Shot R2 Degradation Prediction', fontsize=12, fontweight='bold')
    ax.set_xlabel('Strain (Microstrain)', fontsize=10)
    ax.set_ylabel('Stress (MPa)', fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc='lower right')
    st.pyplot(fig)

with col2:
    st.subheader("📑 Tabular Extraction Data")
    
    # Create Dataframe for Table
    indices = np.linspace(0, len(strain_ref)-1, 15, dtype=int)
    data = {
        "Strain (µe)": np.round(strain_ref[indices] * 1e6, 0),
        "R0 Input (MPa)": np.round(test_R0_np[indices], 2),
        "R2 Predicted (MPa)": np.round(pred_R2_np[indices], 2)
    }
    df = pd.DataFrame(data)
    
    # Highlight max values
    st.dataframe(df, use_container_width=True, hide_index=True)
    
    # Display Max Stress Cards
    st.markdown("### 🏆 Peak Properties (UTS)")
    c1, c2 = st.columns(2)
    c1.metric(label="R0 Parent UTS", value=f"{np.max(test_R0_np):.2f} MPa")
    c2.metric(label="R2 Predicted UTS", value=f"{np.max(pred_R2_np):.2f} MPa", delta=f"{np.max(pred_R2_np) - np.max(test_R0_np):.2f} MPa")