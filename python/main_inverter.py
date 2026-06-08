#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training script for the Inverter-based Capless LDO with DDPG + MLP.

Usage:
    cd python/
    python main_inverter.py
"""

import torch
import numpy as np
import os
import pickle

import gymnasium as gym
from gymnasium.envs.registration import register

from ckt_graphs import GraphInverterLDO
from models import ActorCriticMLP
from ddpg import DDPGAgent
from inverter_ldo import InverterLDOEnv

from datetime import datetime
date = datetime.today().strftime('%Y-%m-%d')

PWD = os.getcwd()
SPICE_NETLIST_DIR = f'{PWD}/simulations'

CktGraph = GraphInverterLDO
GNN = ActorCriticMLP

# Register env
env_id = 'sky130inverter-v0'
env_dict = gym.envs.registration.registry.copy()
for env in env_dict:
    if env_id in env:
        del gym.envs.registration.registry[env]
        break

register(
    id=env_id,
    entry_point='inverter_ldo:InverterLDOEnv',
    max_episode_steps=50,
)

env = gym.make(env_id)

# Training hyperparameters
num_steps            = 2000    # total environment steps
memory_size          = 10000
batch_size           = 32
noise_sigma          = 1.5
noise_sigma_min      = 0.1
noise_sigma_decay    = 0.999
initial_random_steps = 200
noise_type           = 'uniform'

agent = DDPGAgent(
    env,
    CktGraph(),
    GNN().Actor(CktGraph()),
    GNN().Critic(CktGraph()),
    memory_size,
    batch_size,
    noise_sigma,
    noise_sigma_min,
    noise_sigma_decay,
    initial_random_steps=initial_random_steps,
    noise_type=noise_type,
)

print(f"Starting training: {num_steps} steps, action_dim={CktGraph().action_dim}")
agent.train(num_steps)

# Save best result
memory = agent.memory
rews_buf = memory.rews_buf[:num_steps]
best_idx = int(np.argmax(rews_buf))
best_reward = float(np.max(rews_buf))
print(f"\nBest reward: {best_reward:.4f} at step {best_idx}")
print(f"Best action: {memory.acts_buf[best_idx]}")

# Replay best design
print("\nReplaying best design...")
env.step(memory.acts_buf[best_idx])

# Save agent
save_name = f"DDPGAgent_InverterLDO_{date}_noise={noise_type}_reward={best_reward:.2f}_MLP"
os.makedirs('./saved_agents', exist_ok=True)
with open(f'./saved_agents/{save_name}.pkl', 'wb') as f:
    pickle.dump(agent, f)

np.save(f'./saved_memories/rews_{save_name}', rews_buf)
print(f"Agent saved: {save_name}.pkl")
