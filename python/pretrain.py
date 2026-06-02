"""
pretrain.py — Pre-training de l'Actor par Behavior Cloning
           sur les meilleures transitions des mémoires sauvegardées.

Sélectionne le top-K% des transitions (par reward) depuis les fichiers pkl,
entraîne l'Actor à reproduire ces actions via supervised learning (MSE),
et sauvegarde les poids pré-entraînés.

Usage:
    python3 pretrain.py
    python3 pretrain.py --top_k 0.05   # top 5% des transitions
"""
import argparse
import os
import glob
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

from ckt_graphs import GraphLDO
from models import ActorCriticRGCN

date = datetime.today().strftime('%Y-%m-%d')
PWD = os.getcwd()


def load_best_transitions(memory_dir='./saved_memories', top_k=0.10):
    """Charge toutes les mémoires pkl et garde le top-K% par reward."""
    pkl_files = glob.glob(os.path.join(memory_dir, 'memory_*.pkl'))
    if not pkl_files:
        raise FileNotFoundError(f"Aucun fichier memory_*.pkl dans {memory_dir}")

    all_obs, all_acts, all_rews = [], [], []
    for path in pkl_files:
        print(f"  Chargement: {os.path.basename(path)}")
        with open(path, 'rb') as f:
            mem = pickle.load(f)
        n = mem.size
        all_obs.append(mem.obs_buf[:n])
        all_acts.append(mem.acts_buf[:n])
        all_rews.append(mem.rews_buf[:n])

    obs  = np.concatenate(all_obs,  axis=0)
    acts = np.concatenate(all_acts, axis=0)
    rews = np.concatenate(all_rews, axis=0)

    k = max(1, int(top_k * len(rews)))
    top_idx = np.argsort(rews)[-k:]

    print(f"\n  Total transitions: {len(rews)}")
    print(f"  Top {top_k*100:.0f}% sélectionnées: {k} transitions")
    print(f"  Reward range: [{rews[top_idx].min():.3f}, {rews[top_idx].max():.3f}]")

    return obs[top_idx], acts[top_idx], rews[top_idx]


def pretrain(top_k=0.10, epochs=200, lr=1e-3, batch_size=64):
    print("=== Chargement des meilleures transitions ===")
    obs, acts, rews = load_best_transitions(top_k=top_k)

    CktGraph = GraphLDO()
    actor = ActorCriticRGCN().Actor(CktGraph)

    obs_t  = torch.FloatTensor(obs)
    acts_t = torch.FloatTensor(acts)

    # Pondération par reward: les meilleures transitions contribuent plus
    weights = torch.FloatTensor(rews - rews.min() + 1e-6)
    weights = weights / weights.sum() * len(weights)

    dataset = TensorDataset(obs_t, acts_t, weights)
    n_val   = max(1, int(0.1 * len(dataset)))
    n_train = len(dataset) - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size)

    optimizer = optim.Adam(actor.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\n=== Behavior Cloning — {n_train} train, {n_val} val, {epochs} epochs ===")
    best_val = float('inf')
    train_losses, val_losses = [], []
    best_state = None

    for epoch in range(1, epochs + 1):
        actor.train()
        t_loss = 0
        for xb, yb, wb in train_loader:
            pred = actor(xb)
            # MSE pondéré par reward (les bonnes actions comptent plus)
            loss = (wb * ((pred - yb) ** 2).mean(dim=1)).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item() * len(xb)
        t_loss /= n_train

        actor.eval()
        v_loss = 0
        with torch.no_grad():
            for xb, yb, wb in val_loader:
                pred = actor(xb)
                v_loss += ((pred - yb) ** 2).mean().item() * len(xb)
        v_loss /= n_val
        scheduler.step()

        train_losses.append(t_loss)
        val_losses.append(v_loss)

        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.clone() for k, v in actor.state_dict().items()}

        if epoch % 40 == 0:
            print(f"  epoch {epoch:3d}  train={t_loss:.5f}  val={v_loss:.5f}  best={best_val:.5f}")

    # Sauvegarde
    save_path = f'./saved_weights/pretrained_actor_GraphLDO_{date}_top{int(top_k*100)}pct.pth'
    os.makedirs('./saved_weights', exist_ok=True)
    torch.save(best_state, save_path)
    print(f"\nPoids pré-entraînés sauvegardés: {save_path}")
    print(f"Meilleur val_loss: {best_val:.5f}")
    print(f"\nUsage dans main.py:")
    print(f"  agent.actor.load_state_dict(torch.load('{save_path}'))")
    print(f"  agent.actor_target.load_state_dict(torch.load('{save_path}'))")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label='train (pondéré)')
    ax.plot(val_losses, label='val (MSE)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'Behavior Cloning — top {top_k*100:.0f}% transitions')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    fig.tight_layout()
    plt.savefig('pretrain_curve.png', dpi=130)
    print("Figure: pretrain_curve.png")

    return save_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--top_k', type=float, default=0.10,
                        help='Fraction des meilleures transitions à utiliser (défaut: 0.10)')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    pretrain(top_k=args.top_k, epochs=args.epochs, lr=args.lr)
