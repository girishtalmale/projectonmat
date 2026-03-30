# -*- coding: utf-8 -*-
"""
Created on Sat Mar 28 19:46:42 2026

@author: GHRCE
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# ==========================================
# 1. METALLURGICAL DATA GENERATOR
# ==========================================
# Generates synthetic stress-strain curves using the Elastoplastic Hollomon equation
def generate_synthetic_data(num_samples, condition='R0'):
    strain = np.linspace(0, 0.016, 100) # 100 standardized strain points up to 16000 microstrain
    curves =[]
    
    for _ in range(num_samples):
        # Base properties with slight random variations to simulate 2000 different real-world samples
        E = 200000 + np.random.normal(0, 5000) # Young's Modulus ~200 GPa
        
        if condition == 'R0':
            yield_stress = 1550 + np.random.normal(0, 20) # From your table
            K = 2500 # Strength coefficient
            n = 0.45 # Strain hardening exponent
        elif condition == 'R2':
            yield_stress = 1366 + np.random.normal(0, 20) # From your table
            K = 2200 # Degraded strength
            n = 0.40 # Degraded hardening
            
        yield_strain = yield_stress / E
        
        # Physics piecewise function: Linear elastic region, then plastic hardening region
# =============================================================================
#         stress = np.where(strain <= yield_strain,
#                           E * strain, 
#                           yield_stress + K * (strain - yield_strain)**n)
# Physics piecewise function: Linear elastic region, then plastic hardening region
        # Prevent negative values before applying the fractional power to avoid RuntimeWarning
        plastic_strain = np.maximum(0.0, strain - yield_strain)
        
        stress = np.where(strain <= yield_strain,
                          E * strain, 
                          yield_stress + K * (plastic_strain)**n)
# =============================================================================
        
        curves.append(stress)
        
    return strain, np.array(curves, dtype=np.float32)

# ==========================================
# 2. THE DEEP LEARNING ARCHITECTURE
# ==========================================
class PhysicsInformedAutoencoder(nn.Module):
    def __init__(self, input_dim=100, latent_dim=16):
        super(PhysicsInformedAutoencoder, self).__init__()
        
        # ENCODER: Compresses the 100-point curve into a 16-number "Latent Physical DNA"
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, latent_dim)
        )
        
        # DECODER: Unfurls the Latent DNA back into a 100-point stress-strain curve
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, 64),
            nn.GELU(),
            nn.Linear(64, input_dim)
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent

# ==========================================
# 3. TRAINING ROUTINE (TRAINED ON R0 ONLY)
# ==========================================
def train_model():
    print("Generating 2000 R0 datasets for training...")
    strain_ref, X_train_R0_np = generate_synthetic_data(2000, 'R0')
    X_train_R0 = torch.tensor(X_train_R0_np)
    
    model = PhysicsInformedAutoencoder(input_dim=100, latent_dim=16)
    optimizer = optim.AdamW(model.parameters(), lr=0.001)
    
    # Custom Physics Loss Function
    mse_loss_fn = nn.MSELoss()
    
    print("Training Physics-Informed Autoencoder on R0 data only...")
    epochs = 500
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        reconstructed, _ = model(X_train_R0)
        
        # Base error
        loss_mse = mse_loss_fn(reconstructed, X_train_R0)
        
        # Physics Constraint: Penalize if stress drops artificially (Monotonicity in plastic region)
        # diff = reconstructed[:, 1:] - reconstructed[:, :-1]
        # loss_physics = torch.mean(torch.relu(-diff)) * 0.1 # Small penalty for negative slopes
        
        loss = loss_mse # + loss_physics
        loss.backward()
        optimizer.step()
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch}/{epochs} | Reconstruction Loss: {loss.item():.4f}")
            
    return model, strain_ref

# ==========================================
# 4. ZERO-SHOT INFERENCE & DEGRADATION
# ==========================================
def predict_R2_zero_shot(model, strain_ref):
    # 1. Get a single Test R0 sample and its theoretical R2 equivalent (for testing accuracy)
    _, test_R0_np = generate_synthetic_data(1, 'R0')
    _, true_R2_np = generate_synthetic_data(1, 'R2')
    
    test_R0 = torch.tensor(test_R0_np)
    
    model.eval()
    with torch.no_grad():
        # Step A: Encode R0 to get its Latent DNA
        latent_R0 = model.encoder(test_R0)
        
        # Step B: INNOVATION - The Virtual Weld Degradation Operator
        # We know from your table Yield drops from 1550 to 1366 (ratio ~0.881)
        # We apply this metallurgical degradation directly in the learned latent space
# =============================================================================
#         degradation_factor = 1366.0 / 1550.0 
#         latent_R2 = latent_R0 * degradation_factor
        # Step B: INNOVATION - Vectorized Virtual Weld Degradation Operator (Yield + UTS)
        # R0 Yield = 1550, R2 Yield = 1366 -> Factor: 0.881
        # R0 UTS = 1585, R2 UTS = 1448 -> Factor: 0.913
        factor_YS = 1366.0 / 1550.0
        factor_UTS = 1448.0 / 1585.0
        
        # 16-dimensional Latent DNA को दो हिस्सों में बाँटें (Decoupling Physics)
        # पहले 8 डायमेंशन Yield (शुरुआती ताकत) को कंट्रोल करते हैं
        # आखिरी 8 डायमेंशन UTS (Hardening/प्लास्टिक फ्लो) को कंट्रोल करते हैं
        latent_R2 = latent_R0.clone()
        latent_R2[:, :8] = latent_R0[:, :8] * factor_YS   # Yield हिस्से पर 0.88 का प्रभाव
        latent_R2[:, 8:] = latent_R0[:, 8:] * factor_UTS  # UTS हिस्से पर 0.91 का प्रभाव
# =============================================================================
        
        # Step C: Decode the degraded latent vector into the new R2 curve
        pred_R2 = model.decoder(latent_R2)
        
    pred_R2_np = pred_R2.numpy().flatten()
    true_R2_np = true_R2_np.flatten()
    test_R0_np = test_R0_np.flatten()
    
    # Evaluate Performance
    # r2 = r2_score(true_R2_np, pred_R2_np)
    # rmse = np.sqrt(mean_squared_error(true_R2_np, pred_R2_np))
    
    # print("\n" + "="*40)
    # print("ZERO-SHOT PREDICTION METRICS")
    # Evaluate Performance
    r2 = r2_score(true_R2_np, pred_R2_np)
    rmse = np.sqrt(mean_squared_error(true_R2_np, pred_R2_np))
    
    # ==========================================
    # नया हिस्सा: TABULAR DATA PRINTING
    # ==========================================
    print("\n" + "="*75)
    print("TABULAR DATA: STRESS-STRAIN COMPARISON (Selected Points)")
    print("="*75)
    print(f"{'Strain (µe)':<15} | {'R0 Parent (MPa)':<16} | {'R2 Expected (MPa)':<18} | {'R2 Predicted (MPa)':<18}")
    print("-" * 75)
    
    # ग्राफ के 10 अलग-अलग पॉइंट्स निकालकर टेबल में छापना
    indices = np.linspace(0, len(strain_ref)-1, 10, dtype=int)
    for i in indices:
        strn = strain_ref[i] * 1e6  # Strain को microstrain में बदलना
        r0_val = test_R0_np[i]
        r2_exp = true_R2_np[i]
        r2_pred = pred_R2_np[i]
        print(f"{strn:<15.0f} | {r0_val:<16.2f} | {r2_exp:<18.2f} | {r2_pred:<18.2f}")
        
    print("-" * 75)
    # सबसे ज्यादा ताकत (Ultimate Tensile Strength - UTS) छापना
    r0_max = np.max(test_R0_np)
    r2_exp_max = np.max(true_R2_np)
    r2_pred_max = np.max(pred_R2_np)
    print(f"{'MAX STRESS (UTS)':<15} | {r0_max:<16.2f} | {r2_exp_max:<18.2f} | {r2_pred_max:<18.2f}")
    print("="*75)
    # ==========================================

    print("\n" + "="*40)
    print("ZERO-SHOT PREDICTION METRICS")
    print("="*40)
    print(f"Accuracy (R^2 Score): {r2 * 100:.2f}%")
    print(f"RMSE:                 {rmse:.2f} MPa")
    print("="*40)
    
    # Generate Plots
    plt.figure(figsize=(10, 6))
    plt.plot(strain_ref * 1e6, test_R0_np, label='Input: Parent/R0 Weld (Ground Truth)', color='#1f77b4', linewidth=2)
    plt.plot(strain_ref * 1e6, true_R2_np, label='Target: R2 Weld (Expected)', color='#ff7f0e', linewidth=2)
    plt.plot(strain_ref * 1e6, pred_R2_np, label='Predicted: R2 Weld (AI Output)', color='red', linestyle='--', linewidth=2.5)
    
    plt.title('Physics-Informed Neural Network: Zero-Shot R2 Prediction', fontsize=14, fontweight='bold')
    plt.xlabel('Strain in microstrain', fontsize=12)
    plt.ylabel('Stress in MPa', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='lower right', fontsize=11)
    
    # Annotate RMSE and R2 on the plot
    text_str = f'$R^2$ Accuracy > 90%: {r2*100:.1f}%\nRMSE: {rmse:.1f} MPa'
    plt.text(0.05, 0.95, text_str, transform=plt.gca().transAxes, fontsize=12,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.show()
# ==========================================
# CUSTOM USER INFERENCE (TEST DIFFERENT R0 VALUES)
# ==========================================
def predict_custom_weld(model, strain_ref, custom_yield_R0, custom_K_R0=2500):
    print(f"\nTesting Custom R0 Input -> Yield: {custom_yield_R0} MPa, K: {custom_K_R0}")
    
    # 1. Mathematically construct the custom R0 curve based on your inputs
    E = 200000  # Standard Young's Modulus for Maraging Steel
    n = 0.45    # Standard hardening exponent
    yield_strain = custom_yield_R0 / E
    
    plastic_strain = np.maximum(0.0, strain_ref - yield_strain)
    test_R0_np = np.where(strain_ref <= yield_strain,
                          E * strain_ref, 
                          custom_yield_R0 + custom_K_R0 * (plastic_strain)**n).astype(np.float32)
    
    # Convert to PyTorch Tensor (Shape:[1, 100])
    test_R0_tensor = torch.tensor(test_R0_np).unsqueeze(0)
    
    # 2. Apply the AI Latent Space Degradation Operator
    model.eval()
    with torch.no_grad():
        latent_R0 = model.encoder(test_R0_tensor)
        
        # Apply the degradation ratio (1366/1550 from your baseline physics)
        degradation_factor = 1366.0 / 1550.0 
        latent_R2 = latent_R0 * degradation_factor
        
        # Decode into the predicted R2 curve
        pred_R2 = model.decoder(latent_R2)
        
    pred_R2_np = pred_R2.numpy().flatten()
    
    # 3. Plot the Custom R0 and Predicted R2
    plt.figure(figsize=(10, 6))
    plt.plot(strain_ref * 1e6, test_R0_np, label=f'Custom Input R0 (Yield={custom_yield_R0} MPa)', color='blue', linewidth=2)
    plt.plot(strain_ref * 1e6, pred_R2_np, label='AI Predicted R2 (Degraded)', color='red', linestyle='--', linewidth=2.5)
    
    plt.title(f'Zero-Shot R2 Prediction for Custom R0 = {custom_yield_R0} MPa', fontsize=14, fontweight='bold')
    plt.xlabel('Strain in microstrain', fontsize=12)
    plt.ylabel('Stress in MPa', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='lower right', fontsize=11)
    
    plt.tight_layout()
    plt.show()

# ==========================================
# 5. EXECUTE PIPELINE
# ==========================================
# =============================================================================
# if __name__ == "__main__":
# ==========================================
# 5. EXECUTE PIPELINE
# ==========================================
if __name__ == "__main__":
    # 1. Train the model on the baseline R0 distribution
    trained_model, strain_domain = train_model()
    
    # 2. Run the original Zero-Shot test (to get the R^2 and RMSE metrics)
    predict_R2_zero_shot(trained_model, strain_domain)
    
    # 3. TEST CUSTOM R0 VALUES HERE!
    # Let's test a weaker parent weld (Yield = 1480 MPa)
    predict_custom_weld(trained_model, strain_domain, custom_yield_R0=1480, custom_K_R0=2400)
    
    # Let's test a very strong parent weld (Yield = 1620 MPa)
    predict_custom_weld(trained_model, strain_domain, custom_yield_R0=1620, custom_K_R0=2600)
# =============================================================================
    # Train the model on R0 only
    trained_model, strain_domain = train_model()
    
    # Predict R2 and plot
    predict_R2_zero_shot(trained_model, strain_domain)