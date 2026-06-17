#!/usr/bin/env python3
"""Generate English figures for IEEE paper."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os, pickle

FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')
SIM_DIR = os.path.join(os.path.dirname(__file__), 'simulations')
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})

# ─── Fig 1: Learning curves — both topologies side by side ───────────────────
print("Generating Fig 1: Learning curves...")

# GraphLDO rewards
with open('saved_agents/DDPGAgent_GraphLDO_2026-02-12_noise=uniform_reward=-0.14_ActorCriticRGCN_rew_eng=True.pkl','rb') as f:
    agent_g = pickle.load(f)
rews_g = agent_g.memory.rews_buf[:agent_g.total_step]

# InverterLDO rewards
df_inv = pd.read_csv('suivi_stage.csv', on_bad_lines='skip')
rews_i = df_inv['Reward'].values

fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.2))

for ax, rews, title, ylim, color, n_steps in [
    (axes[0], rews_g,
     '(a) Topology 1: Differential-Pair LDO\n(PSRR / PM / $I_q$ / $V_{drop}$ reward)',
     (-14, 1), '#E53935', 10000),
    (axes[1], rews_i,
     '(b) Topology 2: Inverter-Based Capless LDO\n(Transient-enhanced reward)',
     (-8, 2.5), '#1565C0', len(rews_i)),
]:
    steps = np.arange(1, len(rews)+1)
    rolling = pd.Series(rews).rolling(50, min_periods=1).mean().values
    ax.plot(steps, rews,   color=color, alpha=0.2, linewidth=0.6, label='Instantaneous reward')
    ax.plot(steps, rolling, color=color, linewidth=1.8, label='Rolling mean (50 steps)')
    ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.6, label='All specs met (R=0)')
    best_idx = int(np.argmax(rews))
    ax.axvline(best_idx+1, color='green', linestyle=':', linewidth=1.2)
    ax.annotate(f'Best: {rews[best_idx]:.2f}\n@ step {best_idx+1}',
                xy=(best_idx+1, rews[best_idx]),
                xytext=(best_idx+1 + n_steps*0.05, rews[best_idx] - abs(ylim[1]-ylim[0])*0.1),
                fontsize=7.5, color='green',
                arrowprops=dict(arrowstyle='->', color='green', lw=1))
    ax.set_xlabel('Simulation Step', fontsize=9)
    ax.set_ylabel('Reward', fontsize=9)
    ax.set_title(title, fontsize=8.5)
    ax.set_ylim(ylim)
    ax.set_xlim([0, n_steps])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc='lower right')

plt.tight_layout(pad=1.0)
plt.savefig(os.path.join(FIG_DIR, 'paper_learning_curves.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIG_DIR, 'paper_learning_curves.png'), dpi=200, bbox_inches='tight')
print("  Saved paper_learning_curves")
plt.close()

# ─── Fig 2: Load transient response (single column, English) ────────────────
print("Generating Fig 2: Load transient...")

data = np.loadtxt(os.path.join(SIM_DIR, 'inverter_ldo_tb_load_transient'))
t_s = data[:, 0]; vout_V = data[:, 1]
mask = (t_s >= 0.5e-6) & (t_s <= 5e-6)
t_us_raw = t_s[mask] * 1e6; vout_raw = vout_V[mask] * 1000
WIN = 20
vout_s = np.convolve(vout_raw, np.ones(WIN)/WIN, mode='same')
t_us = t_us_raw[WIN:-WIN]; vout = vout_s[WIN:-WIN]
vout_ss = np.mean(vout[(t_us >= 0.6) & (t_us <= 0.95)])
undershoot = vout[(t_us >= 1.0) & (t_us <= 1.5)].min()
overshoot  = vout[(t_us >= 1.5) & (t_us <= 2.5)].max()
t_under = t_us[(t_us >= 1.0) & (t_us <= 1.5)][vout[(t_us >= 1.0) & (t_us <= 1.5)].argmin()]
t_over  = t_us[(t_us >= 1.5) & (t_us <= 2.5)][vout[(t_us >= 1.5) & (t_us <= 2.5)].argmax()]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 4.5), sharex=True,
                                gridspec_kw={'height_ratios': [3, 1]})

ax1.plot(t_us, vout, color='#1565C0', linewidth=1.5)
ax1.axhline(806, color='gray', linestyle='--', linewidth=1., alpha=0.7, label='$V_{reg}$ = 806 mV')
ax1.fill_between(t_us, 786, 826, alpha=0.1, color='gray', label='±20 mV band')
ax1.axhline(640, color='red', linestyle='--', linewidth=1., alpha=0.8, label='Min undershoot = 640 mV')
ax1.axhline(967, color='orange', linestyle='--', linewidth=1., alpha=0.8, label='Max overshoot = 967 mV')

ax1.annotate('', xy=(t_under, undershoot), xytext=(t_under, vout_ss),
             arrowprops=dict(arrowstyle='<->', color='#C62828', lw=1.2))
ax1.text(t_under+0.12, (undershoot+vout_ss)/2,
         f'$\\Delta$V={vout_ss-undershoot:.0f} mV\n({undershoot:.0f} mV)', fontsize=7, color='#C62828')
ax1.annotate('', xy=(t_over, overshoot), xytext=(t_over, vout_ss),
             arrowprops=dict(arrowstyle='<->', color='#E65100', lw=1.2))
ax1.text(t_over+0.12, (overshoot+vout_ss)/2,
         f'$\\Delta$V={overshoot-vout_ss:.0f} mV\n({overshoot:.0f} mV)', fontsize=7, color='#E65100')

for t_step in [1.0, 1.5]:
    ax1.axvline(t_step, color='black', linestyle=':', linewidth=0.8, alpha=0.5)
ax1.set_ylabel('$V_{out}$ (mV)', fontsize=9)
ax1.set_ylim([580, 1000])
ax1.legend(fontsize=6.5, loc='upper right', ncol=1)
ax1.grid(True, alpha=0.3)
ax1.set_title('Load Transient Response — Best Design\n(Step 727, TT corner, T=27°C)', fontsize=8.5)

IL_t = [0.5, 1.0, 1.0, 1.5, 1.5, 5.0]
IL_mA = [10, 10, 100, 100, 10, 10]
ax2.step(IL_t, IL_mA, where='post', color='#FF6F00', linewidth=2.)
ax2.set_ylabel('$I_L$ (mA)', fontsize=9)
ax2.set_xlabel('Time (µs)', fontsize=9)
ax2.set_ylim([0, 130]); ax2.set_xlim([0.5, 5.0])
ax2.grid(True, alpha=0.3)
for t_step in [1.0, 1.5]:
    ax2.axvline(t_step, color='black', linestyle=':', linewidth=0.8, alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'paper_load_transient.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIG_DIR, 'paper_load_transient.png'), dpi=200, bbox_inches='tight')
print("  Saved paper_load_transient")
plt.close()

# ─── Fig 3: PVT + Temperature robustness (compact, 2-column) ────────────────
print("Generating Fig 3: PVT robustness...")

metrics_labels = ['$V_{out}$@10mA\n(mV)', 'Undershoot\n(mV)', 'Overshoot\n(mV)',
                  'Load Reg.\n(mV)', '$I_q$\n(mA)']
specs_lo = [786, 640, None, None, None]
specs_hi = [826, None, 967, 20, 1.0]

# Process corners (TT/SS/FF)
proc_data = {
    'TT': [821.4, 746.4, 865.0, 0.71, 0.852],
    'SS': [821.0, 724.2, 875.0, 0.85, 0.660],
    'FF': [821.5, 759.2, 863.2, 0.72, 1.060],
}
# Temperature corners
temp_data = {
    '−40°C': [827.9, 769.2, 862.6, 0.52, 0.740],
    '27°C':  [821.4, 746.4, 865.0, 0.71, 0.852],
    '+85°C': [816.4, 722.6, 873.5, 1.06, 0.973],
}

fig, axes = plt.subplots(2, 5, figsize=(7.16, 4.5))
proc_colors = ['#4CAF50', '#2196F3', '#FF5722']
temp_colors = ['#1565C0', '#4CAF50', '#C62828']

for row, (data_dict, colors, row_label) in enumerate([
    (proc_data, proc_colors, 'Process Corners (TT/SS/FF)'),
    (temp_data, temp_colors, 'Temperature Corners (−40/27/+85°C)'),
]):
    for col, (label, lo, hi) in enumerate(zip(metrics_labels, specs_lo, specs_hi)):
        ax = axes[row, col]
        vals = [data_dict[k][col] for k in data_dict]
        keys = list(data_dict.keys())
        bars = ax.bar(keys, vals, color=colors, width=0.55, edgecolor='white', linewidth=0.5)
        if hi is not None:
            ax.axhline(hi, color='red', linestyle='--', linewidth=1.2, alpha=0.8)
        if lo is not None:
            ax.axhline(lo, color='orange', linestyle='--', linewidth=1.2, alpha=0.8)
        for bar, val in zip(bars, vals):
            ok = True
            if hi and val > hi: ok = False
            if lo and val < lo: ok = False
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(vals)*0.02,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=6.5,
                    color='green' if ok else 'red', fontweight='bold')
            bar.set_edgecolor('red' if not ok else 'white')
            bar.set_linewidth(2 if not ok else 0.5)
        ax.tick_params(axis='x', labelsize=6.5)
        ax.tick_params(axis='y', labelsize=6.5)
        ax.grid(axis='y', alpha=0.3)
        if col == 0:
            ax.set_ylabel(row_label, fontsize=7, fontweight='bold')
        if row == 0:
            ax.set_title(label, fontsize=7.5, fontweight='bold')

plt.suptitle('PVT and Temperature Robustness — Inverter-Based LDO, RL Best Design (Step 727)',
             fontsize=9, fontweight='bold', y=1.01)
plt.tight_layout(pad=0.6)
plt.savefig(os.path.join(FIG_DIR, 'paper_pvt_robustness.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIG_DIR, 'paper_pvt_robustness.png'), dpi=200, bbox_inches='tight')
print("  Saved paper_pvt_robustness")
plt.close()

# ─── Fig 4: PSRR ────────────────────────────────────────────────────────────
print("Generating Fig 4: PSRR...")
psrr_data = np.loadtxt(os.path.join(SIM_DIR, 'inverter_ldo_tb_psrr'))
freq = psrr_data[:, 0]; psrr_dB = -20*np.log10(psrr_data[:, 1])

fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.semilogx(freq, psrr_dB, color='#1565C0', linewidth=2.)
ax.set_xlabel('Frequency (Hz)', fontsize=9)
ax.set_ylabel('PSRR (dB)', fontsize=9)
ax.set_title('PSRR vs. Frequency\n(Best Design, TT Corner, T=27°C)', fontsize=8.5)
ax.grid(True, which='both', alpha=0.3)
ax.set_xlim([1e3, 1e9])

# Mark only 1 kHz point — value shown in text box
idx1k = np.argmin(np.abs(freq - 1e3))
ax.plot(freq[idx1k], psrr_dB[idx1k], 'o', color='#1565C0', markersize=5)

p1k = psrr_dB[np.argmin(np.abs(freq-1e3))]
ax.text(0.97, 0.97,
        f'PSRR @ 1 kHz = {p1k:.1f} dB\nFlat across 1 kHz–1 GHz',
        transform=ax.transAxes, fontsize=7.5, ha='right', va='top',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.4))
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'paper_psrr.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIG_DIR, 'paper_psrr.png'), dpi=200, bbox_inches='tight')
print("  Saved paper_psrr")
plt.close()

print("\nAll paper figures generated in", FIG_DIR)
