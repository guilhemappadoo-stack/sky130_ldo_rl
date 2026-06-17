#!/usr/bin/env python3
"""Load transient waveform — key LDO figure for the report."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

SIM_DIR = os.path.join(os.path.dirname(__file__), 'simulations')
FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')

# Load data: columns t_vout, vout, t_vcp, vcp, t_vota, vota
data = np.loadtxt(os.path.join(SIM_DIR, 'inverter_ldo_tb_load_transient'))
t_s    = data[:, 0]
vout_V = data[:, 1]
vcp_V  = data[:, 3]

# Focus window: 0.5us to 5us (after startup settles)
mask = (t_s >= 0.5e-6) & (t_s <= 5e-6)
t_us_raw = t_s[mask] * 1e6
vout_raw = vout_V[mask] * 1000   # mV
vcp_raw  = vcp_V[mask]

# Smooth to remove 1GHz CC-CP ripple (window ~20pts ≈ 5ns >> 1ns clock period)
from numpy.lib.stride_tricks import sliding_window_view
WIN = 20
vout_s = np.convolve(vout_raw, np.ones(WIN)/WIN, mode='same')
vcp_s  = np.convolve(vcp_raw,  np.ones(WIN)/WIN, mode='same')
# Trim edges affected by convolution
t_us  = t_us_raw[WIN:-WIN]
vout  = vout_s[WIN:-WIN]
vcp   = vcp_s[WIN:-WIN]

# Key values — use proper measurement windows matching ngspice meas commands
vout_ss    = np.mean(vout[(t_us >= 0.6) & (t_us <= 0.95)])
mask_under = (t_us >= 1.0) & (t_us <= 1.5)
mask_over  = (t_us >= 1.5) & (t_us <= 2.5)
undershoot = vout[mask_under].min()
overshoot  = vout[mask_over].max()
t_under    = t_us[mask_under][vout[mask_under].argmin()]
t_over_idx_local = vout[mask_over].argmax()
t_over     = t_us[mask_over][t_over_idx_local]

print(f"Vout SS:    {vout_ss:.1f} mV")
print(f"Undershoot: {undershoot:.1f} mV  at t={t_under:.3f} µs")
print(f"Overshoot:  {overshoot:.1f} mV  at t={t_over:.3f} µs")
print(f"Recovery:   {vout_ss - undershoot:.1f} mV dip, {overshoot - vout_ss:.1f} mV spike")

# ── Figure ────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                gridspec_kw={'height_ratios': [3, 1]})
fig.suptitle('Réponse Transitoire de Charge — LDO Inverseur SKY130\n'
             'Design RL step 727 ($V_{dd}$=1.8V, coin TT, T=27°C)',
             fontsize=11, fontweight='bold')

# ── Top: Vout ─────────────────────────────────────────────────────────────────
ax1.plot(t_us, vout, color='#2196F3', linewidth=1.8, label='$V_{out}$')

# Target band
ax1.axhline(806, color='gray', linestyle='--', linewidth=1.2, alpha=0.6)
ax1.axhline(826, color='gray', linestyle=':', linewidth=0.8, alpha=0.4)
ax1.axhline(786, color='gray', linestyle=':', linewidth=0.8, alpha=0.4)
ax1.fill_between(t_us, 786, 826, alpha=0.08, color='gray',
                 label='$V_{reg}$ ± 20 mV')

# Spec lines
ax1.axhline(640, color='red', linestyle='--', linewidth=1.2, alpha=0.7,
            label='Spec undershoot min = 640 mV')
ax1.axhline(967, color='orange', linestyle='--', linewidth=1.2, alpha=0.7,
            label='Spec overshoot max = 967 mV')

# Undershoot annotation
ax1.annotate('',
             xy=(t_under, undershoot),
             xytext=(t_under, vout_ss),
             arrowprops=dict(arrowstyle='<->', color='#E53935', lw=1.5))
ax1.text(t_under + 0.08, (undershoot + vout_ss)/2,
         f'Undershoot\n{vout_ss - undershoot:.0f} mV\n({undershoot:.0f} mV)',
         fontsize=8.5, color='#E53935', va='center')

# Overshoot annotation
ax1.annotate('',
             xy=(t_over, overshoot),
             xytext=(t_over, vout_ss),
             arrowprops=dict(arrowstyle='<->', color='#FF6F00', lw=1.5))
ax1.text(t_over + 0.08, (overshoot + vout_ss)/2,
         f'Overshoot\n{overshoot - vout_ss:.0f} mV\n({overshoot:.0f} mV)',
         fontsize=8.5, color='#FF6F00', va='center')

# Load step markers
for t_step, label in [(1.0, '10→100 mA'), (1.5, '100→10 mA')]:
    ax1.axvline(t_step, color='black', linestyle=':', linewidth=1.2, alpha=0.5)
    ax1.text(t_step + 0.03, 730, label, fontsize=8, color='black',
             rotation=90, va='bottom')

ax1.set_ylabel('$V_{out}$ (mV)', fontsize=12)
ax1.set_ylim([600, 980])
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=9, loc='upper right', ncol=2)

# Settling time annotation
target_band = 5  # ±5mV (0.6% of 806mV ~ 1% criteria)
settled_mask = (t_us > 1.5) & (np.abs(vout - vout_ss) < target_band)
if settled_mask.any():
    t_settled = t_us[settled_mask][0]
    ax1.axvline(t_settled, color='green', linestyle='--', linewidth=1.2, alpha=0.7)
    ax1.text(t_settled + 0.05, 960,
             f'Rétabli\n@ {t_settled:.2f} µs', fontsize=8, color='green')

# ── Bottom: Load current ──────────────────────────────────────────────────────
IL_t  = [0.5, 1.0, 1.0, 1.5, 1.5, 5.0]
IL_mA = [10,  10,  100, 100, 10,  10]
ax2.step(IL_t, IL_mA, where='post', color='#FF9800', linewidth=2.5,
         label='$I_L$ (mA)')
ax2.set_ylabel('$I_L$ (mA)', fontsize=11)
ax2.set_xlabel('Temps (µs)', fontsize=12)
ax2.set_ylim([0, 130])
ax2.set_xlim([0.5, 5.0])
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=9, loc='upper right')

for t_step in [1.0, 1.5]:
    ax2.axvline(t_step, color='black', linestyle=':', linewidth=1.2, alpha=0.5)

plt.tight_layout()
out = os.path.join(FIG_DIR, 'load_transient.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"Saved: {out}")
plt.close()
