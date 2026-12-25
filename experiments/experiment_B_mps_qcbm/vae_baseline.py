"""Tabular VAE baseline for minority-class augmentation.

Trains exclusively on minority-class training data. Generates synthetic samples
for comparison with MPS-QCBM and SMOTE using the same evaluation protocol.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler

from prepare_data import CONTINUOUS_FEATURES, load_raw_train_test


class TabularVAE(nn.Module):
    """Variational autoencoder for tabular data."""

    def __init__(self, input_dim: int, latent_dim: int = 8, hidden_dim: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),  # Output in [0, 1] to match MinMaxScaler
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    """VAE loss: reconstruction (MSE) + beta * KL divergence."""
    recon_loss = nn.functional.mse_loss(recon_x, x, reduction='sum')
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl_div


def train_vae(
    data: np.ndarray,
    latent_dim: int = 8,
    hidden_dim: int = 64,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    beta: float = 0.1,
    seed: int = 42,
) -> dict:
    """Train VAE on minority-class data."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Convert to tensor
    data_tensor = torch.FloatTensor(data).to(device)
    dataset = torch.utils.data.TensorDataset(data_tensor)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize model
    model = TabularVAE(data.shape[1], latent_dim, hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Training loop
    history = []
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch, in dataloader:
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss = vae_loss(recon, batch, mu, logvar, beta)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(data)
        history.append({"epoch": epoch + 1, "loss": avg_loss})

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

    return {
        "model": model.cpu(),
        "history": history,
        "latent_dim": latent_dim,
        "hidden_dim": hidden_dim,
    }


def generate_samples(model: TabularVAE, n_samples: int, seed: int | None = None) -> np.ndarray:
    """Generate synthetic samples from trained VAE."""
    if seed is not None:
        torch.manual_seed(seed)

    model.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, model.latent_dim)
        samples = model.decode(z).numpy()

    return samples


def main() -> None:
    """Train VAE on minority class and generate samples."""
    output_dir = Path(__file__).parent / "outputs" / "vae_baseline"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load minority-class training data
    train, _ = load_raw_train_test()
    minority = train.loc[train.diabetes.eq(1), CONTINUOUS_FEATURES]

    # Fit scaler on minority data
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(minority)

    print(f"Training VAE on {len(minority)} minority samples...")
    start_time = time.perf_counter()

    # Train VAE
    result = train_vae(
        scaled,
        latent_dim=8,
        hidden_dim=64,
        epochs=100,
        batch_size=64,
        lr=1e-3,
        beta=0.01,  # Lower beta to encourage diversity
        seed=42,
    )

    training_time = time.perf_counter() - start_time

    # Save model
    checkpoint = {
        "model_state": result["model"].state_dict(),
        "scaler": scaler,
        "feature_names": CONTINUOUS_FEATURES,
        "latent_dim": result["latent_dim"],
        "hidden_dim": result["hidden_dim"],
        "training_seconds": training_time,
        "training_samples": len(minority),
    }

    with (output_dir / "vae_model.pkl").open("wb") as f:
        pickle.dump(checkpoint, f)

    # Save training history
    with (output_dir / "training_history.json").open("w") as f:
        json.dump(result["history"], f, indent=2)

    # Generate samples at 30%, 40%, 50%
    for ratio in [30, 40, 50]:
        n_samples = int(len(minority) * ratio / 100)
        samples_scaled = generate_samples(result["model"], n_samples, seed=42)
        samples = scaler.inverse_transform(samples_scaled)
        df = pd.DataFrame(samples, columns=CONTINUOUS_FEATURES)

        path = output_dir / f"synthetic_{ratio}.csv"
        df.to_csv(path, index=False)
        print(f"Generated {len(df)} samples: {path}")

    print(f"\nVAE training complete ({training_time:.2f}s)")
    print(f"Model saved: {output_dir / 'vae_model.pkl'}")


if __name__ == "__main__":
    main()
