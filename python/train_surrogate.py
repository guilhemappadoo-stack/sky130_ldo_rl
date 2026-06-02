"""
train_surrogate.py — Entraîne un MLP sur suivi_stage.csv pour prédire la reward
                     à partir des actions (W/L des transistors).

Ce surrogate permet de filtrer les actions prometteuses pendant l'exploration
sans lancer ngspice, réduisant le nombre de simulations coûteuses.

Usage:
    python3 train_surrogate.py          # entraîne et sauvegarde surrogate_model.pt
    python3 train_surrogate.py --eval   # évalue le modèle sauvegardé
"""
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

CSV_PATH = 'suivi_stage.csv'
MODEL_PATH = 'surrogate_model.pt'

ACTION_COLS = [f'Action_{i}' for i in range(13)]
TARGET_COL = 'Reward'


class SurrogateMLP(nn.Module):
    """MLP prédit la reward depuis les 13 actions normalisées [-1, 1]."""
    def __init__(self, input_dim=13, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def predict(self, actions: np.ndarray) -> np.ndarray:
        """Interface numpy pour utilisation dans ddpg.py."""
        self.eval()
        with torch.no_grad():
            t = torch.FloatTensor(actions)
            if t.dim() == 1:
                t = t.unsqueeze(0)
            return self.forward(t).numpy()


def load_data():
    df = pd.read_csv(CSV_PATH, on_bad_lines='skip')
    # Garde uniquement les lignes avec toutes les colonnes nécessaires
    df = df.dropna(subset=ACTION_COLS + [TARGET_COL])
    X = df[ACTION_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.float32)
    print(f"Données chargées: {len(df)} lignes valides  |  reward: min={y.min():.3f}  max={y.max():.3f}  mean={y.mean():.3f}")
    return X, y


def train():
    X, y = load_data()

    dataset = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(y))
    n_val = int(0.15 * len(dataset))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=512, shuffle=False)

    model = SurrogateMLP()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    criterion = nn.MSELoss()

    best_val = float('inf')
    train_losses, val_losses = [], []

    print(f"\nEntraînement: {n_train} train  {n_val} val")
    for epoch in range(1, 201):
        model.train()
        t_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            t_loss += loss.item() * len(xb)
        t_loss /= n_train

        model.eval()
        v_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                v_loss += criterion(model(xb), yb).item() * len(xb)
        v_loss /= n_val
        scheduler.step(v_loss)

        train_losses.append(t_loss)
        val_losses.append(v_loss)

        if v_loss < best_val:
            best_val = v_loss
            torch.save(model.state_dict(), MODEL_PATH)

        if epoch % 20 == 0:
            print(f"  epoch {epoch:3d}  train_loss={t_loss:.5f}  val_loss={v_loss:.5f}  best={best_val:.5f}")

    print(f"\nMeilleur val_loss: {best_val:.5f}  → modèle sauvegardé: {MODEL_PATH}")

    # Courbe d'apprentissage
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label='train')
    ax.plot(val_losses, label='val')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss')
    ax.set_title('Surrogate MLP — courbe apprentissage')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    fig.tight_layout()
    plt.savefig('surrogate_training.png', dpi=130)
    print("Figure: surrogate_training.png")


def evaluate():
    X, y = load_data()
    model = SurrogateMLP()
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    with torch.no_grad():
        y_pred = model(torch.FloatTensor(X)).numpy()

    mae  = np.mean(np.abs(y_pred - y))
    rmse = np.sqrt(np.mean((y_pred - y) ** 2))
    corr = np.corrcoef(y_pred, y)[0, 1]
    print(f"\n=== Évaluation surrogate ===")
    print(f"  MAE  = {mae:.4f}")
    print(f"  RMSE = {rmse:.4f}")
    print(f"  Corr = {corr:.4f}")

    # Top-K accuracy: parmi les 10% meilleures prédictions, combien sont vraiment bonnes?
    k = int(0.10 * len(y))
    pred_top_idx = np.argsort(y_pred)[-k:]
    true_top_idx = set(np.argsort(y)[-k:])
    overlap = len(set(pred_top_idx) & true_top_idx)
    print(f"  Top-10% recall = {overlap/k:.2%}  ({overlap}/{k} bonnes actions identifiées)")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y, y_pred, alpha=0.2, s=5)
    lims = [min(y.min(), y_pred.min()), max(y.max(), y_pred.max())]
    ax.plot(lims, lims, 'r--', linewidth=1)
    ax.set_xlabel('Reward réelle')
    ax.set_ylabel('Reward prédite')
    ax.set_title(f'Surrogate vs réalité  (corr={corr:.3f})')
    ax.grid(True, linestyle='--', alpha=0.4)
    fig.tight_layout()
    plt.savefig('surrogate_eval.png', dpi=130)
    print("Figure: surrogate_eval.png")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval', action='store_true')
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if args.eval:
        evaluate()
    else:
        train()
        evaluate()
