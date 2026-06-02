"""
benchmark_topologies.py — Comparaison GraphLDO (OTA diff pair 5T) vs GraphLDOFoldedCascode
Même seed, même budget (NUM_STEPS), même architecture RGCN.
Lance depuis python/ :
    python3 benchmark_topologies.py
"""
import numpy as np
import torch
import os
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium.envs.registration import register
from datetime import datetime

from ckt_graphs import GraphLDO, GraphLDOFoldedCascode
from models import ActorCriticRGCN
from ddpg import DDPGAgent

date = datetime.today().strftime('%Y-%m-%d')
PWD = os.getcwd()

# --- Hyperparamètres communs ---
SEED = 42
NUM_STEPS = 5000
MEMORY_SIZE = 100000
BATCH_SIZE = 128
NOISE_SIGMA = 2
NOISE_SIGMA_MIN = 0.1
NOISE_SIGMA_DECAY = 0.999
INITIAL_RANDOM_STEPS = 500
NOISE_TYPE = 'uniform'


def train_topology(env_id, entry_point, CktGraph, label):
    """Entraîne un agent DDPG et retourne le vecteur de rewards."""
    env_dict = gym.envs.registration.registry.copy()
    for e in list(env_dict):
        if env_id in e:
            del gym.envs.registration.registry[e]
    register(id=env_id, entry_point=entry_point, max_episode_steps=50)
    env = gym.make(env_id)

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    GNN = ActorCriticRGCN
    agent = DDPGAgent(
        env, CktGraph(),
        GNN().Actor(CktGraph()),
        GNN().Critic(CktGraph()),
        MEMORY_SIZE, BATCH_SIZE,
        NOISE_SIGMA, NOISE_SIGMA_MIN, NOISE_SIGMA_DECAY,
        initial_random_steps=INITIAL_RANDOM_STEPS,
        noise_type=NOISE_TYPE,
    )
    agent.train(NUM_STEPS)

    rews = agent.memory.rews_buf[:NUM_STEPS].copy()
    best_rew = float(np.max(rews))
    print(f"\n[{label}] Best reward: {best_rew:.3f}  |  Mean last 100: {np.mean(rews[-100:]):.3f}")

    os.makedirs('./saved_agents', exist_ok=True)
    os.makedirs('./saved_memories', exist_ok=True)
    with open(f'./saved_agents/DDPGAgent_{label}_{date}_benchmark.pkl', 'wb') as f:
        pickle.dump(agent, f)
    np.save(f'./saved_memories/rews_buf_{label}_{date}_benchmark', rews)
    print(f"Agent sauvegardé: saved_agents/DDPGAgent_{label}_{date}_benchmark.pkl")

    return rews


def plot_comparison(rews_dict):
    """Plot les courbes de reward des deux topologies côte à côte."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {'GraphLDO': 'steelblue', 'GraphLDOFoldedCascode': 'darkorange'}

    for ax, (label, rews) in zip(axes, rews_dict.items()):
        running_max = np.maximum.accumulate(rews)
        ax.plot(rews, alpha=0.3, color=colors[label], linewidth=0.8, label='reward par step')
        ax.plot(running_max, color=colors[label], linewidth=2, label='meilleur cumulé')
        ax.axhline(0, color='red', linestyle='--', alpha=0.5, linewidth=1, label='seuil succès')
        ax.set_xlabel('Step')
        ax.set_ylabel('Reward')
        ax.set_title(label)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.4)

    fig.suptitle(f'Comparaison topologies OTA — {NUM_STEPS} steps, seed={SEED}', fontsize=13)
    fig.tight_layout()

    print("\n=== Résumé comparatif ===")
    for label, rews in rews_dict.items():
        best = np.max(rews)
        mean_last = np.mean(rews[-100:]) if len(rews) >= 100 else np.mean(rews)
        steps_positive = int(np.sum(rews > 0))
        print(f"  {label:<30} best={best:.3f}  mean_last100={mean_last:.3f}  steps>0={steps_positive}")

    out_path = f'topology_comparison_{date}.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\nFigure sauvegardée: {out_path}")


if __name__ == '__main__':
    rews_dict = {}

    print("=" * 60)
    print("TOPOLOGIE 1: GraphLDO (OTA diff pair 5T)")
    print("=" * 60)
    rews_dict['GraphLDO'] = train_topology(
        'sky130ldo-v0', 'ldo:LDOEnv', GraphLDO, 'GraphLDO'
    )

    print("\n" + "=" * 60)
    print("TOPOLOGIE 2: GraphLDOFoldedCascode")
    print("=" * 60)
    rews_dict['GraphLDOFoldedCascode'] = train_topology(
        'sky130ldo_fc-v0', 'ldo_folded_cascode:LDOFoldedCascodeEnv',
        GraphLDOFoldedCascode, 'GraphLDOFoldedCascode'
    )

    plot_comparison(rews_dict)
