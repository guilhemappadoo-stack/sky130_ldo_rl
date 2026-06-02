"""
benchmark_architectures.py — Comparaison RGCN vs GCN vs GAT vs MLP
Même seed, même budget (NUM_STEPS), même topologie GraphLDO.
Lance depuis python/ :
    python3 benchmark_architectures.py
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

from ckt_graphs import GraphLDO
from models import ActorCriticRGCN, ActorCriticGCN, ActorCriticGAT, ActorCriticMLP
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

ARCHITECTURES = {
    'RGCN': ActorCriticRGCN,
    'GCN':  ActorCriticGCN,
    'GAT':  ActorCriticGAT,
    'MLP':  ActorCriticMLP,
}


def make_env(env_id):
    env_dict = gym.envs.registration.registry.copy()
    for e in list(env_dict):
        if env_id in e:
            del gym.envs.registration.registry[e]
    register(id=env_id, entry_point='ldo:LDOEnv', max_episode_steps=50)
    return gym.make(env_id)


def train_architecture(arch_name, GNN_class, env):
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    CktGraph = GraphLDO
    agent = DDPGAgent(
        env, CktGraph(),
        GNN_class().Actor(CktGraph()),
        GNN_class().Critic(CktGraph()),
        MEMORY_SIZE, BATCH_SIZE,
        NOISE_SIGMA, NOISE_SIGMA_MIN, NOISE_SIGMA_DECAY,
        initial_random_steps=INITIAL_RANDOM_STEPS,
        noise_type=NOISE_TYPE,
    )
    agent.train(NUM_STEPS)

    rews = agent.memory.rews_buf[:NUM_STEPS].copy()
    best = float(np.max(rews))
    print(f"\n[{arch_name}] Best: {best:.3f}  |  Mean last 100: {np.mean(rews[-100:]):.3f}")

    os.makedirs('./saved_agents', exist_ok=True)
    os.makedirs('./saved_memories', exist_ok=True)
    with open(f'./saved_agents/DDPGAgent_{arch_name}_{date}_arch_bench.pkl', 'wb') as f:
        pickle.dump(agent, f)
    np.save(f'./saved_memories/rews_buf_{arch_name}_{date}_arch_bench', rews)

    return rews


def plot_comparison(rews_dict):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = {'RGCN': 'steelblue', 'GCN': 'darkorange', 'GAT': 'seagreen', 'MLP': 'crimson'}
    axes_flat = axes.flatten()

    summary = []
    for ax, (name, rews) in zip(axes_flat, rews_dict.items()):
        running_max = np.maximum.accumulate(rews)
        ax.plot(rews, alpha=0.3, color=colors[name], linewidth=0.8)
        ax.plot(running_max, color=colors[name], linewidth=2, label='meilleur cumulé')
        ax.axhline(0, color='red', linestyle='--', alpha=0.5, linewidth=1)
        ax.set_title(name, fontsize=12)
        ax.set_xlabel('Step')
        ax.set_ylabel('Reward')
        ax.legend(fontsize=8)
        ax.grid(True, linestyle='--', alpha=0.4)
        summary.append((name, np.max(rews), np.mean(rews[-100:])))

    fig.suptitle(f'Benchmark architectures GNN — GraphLDO — {NUM_STEPS} steps, seed={SEED}', fontsize=13)
    fig.tight_layout()

    print("\n=== Résumé comparatif ===")
    summary.sort(key=lambda x: -x[1])
    for name, best, mean_last in summary:
        print(f"  {name:<6}  best={best:.3f}  mean_last100={mean_last:.3f}")

    out = f'architecture_comparison_{date}.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\nFigure: {out}")


if __name__ == '__main__':
    rews_dict = {}

    for arch_name, GNN_class in ARCHITECTURES.items():
        print("\n" + "=" * 55)
        print(f"ARCHITECTURE: {arch_name}")
        print("=" * 55)
        env = make_env(f'sky130ldo_{arch_name.lower()}-v0')
        rews_dict[arch_name] = train_architecture(arch_name, GNN_class, env)

    plot_comparison(rews_dict)
