#!/usr/bin/env python3
"""Startup transient plot — standalone figure for the report."""

import numpy as np
import matplotlib.pyplot as plt
import os

SIM_DIR = os.path.join(os.path.dirname(__file__), 'simulations')
FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')

data = np.loadtxt(os.path.join(SIM_DIR, 'inverter_ldo_tb_startup'))
# columns: t_vout, vout, t_vcp, vcp, t_vota, vota
t_us   = data[:, 0] * 1e6
vout_mV = data[:, 1] * 1000
vcp_V   = data[:, 3]
vota_V  = data[:, 5]

fig, ax1 = plt.subplots(figsize=(8, 4.5))

color_vout = '#4CAF50'
color_vcp  = '#9C27B0'
color_vota = '#FF9800'

ax1.plot(t_us, vout_mV, color=color_vout, linewidth=2.5, label='$V_{out}$ (mV, axe gauche)')
ax1.axhline(806, color='gray', linestyle='--', linewidth=1.2, alpha=0.7, label='$V_{reg}$ = 806 mV')
ax1.axhline(826, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
ax1.axhline(786, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
ax1.fill_between(t_us, 786, 826, alpha=0.07, color='gray', label='±20 mV autour de 806 mV')

# Find settling time (±1% band around steady state)
ss_val = np.mean(vout_mV[int(len(t_us)*0.7):])
settled_idx = np.where(
    (vout_mV >= ss_val * 0.99) & (vout_mV <= ss_val * 1.01)
)[0]
if len(settled_idx) > 0:
    t_s = t_us[settled_idx[0]]
    ax1.axvline(t_s, color='red', linestyle=':', linewidth=1.5, alpha=0.7)
    ax1.annotate(f'Régime établi\n@ {t_s:.2f} µs\n$V_{{out}}$={ss_val:.0f} mV',
                 xy=(t_s, ss_val),
                 xytext=(t_s + 0.15, ss_val - 80),
                 fontsize=9, color='red',
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.2))

ax1.set_xlabel('Temps (µs)', fontsize=12)
ax1.set_ylabel('$V_{out}$ (mV)', fontsize=12, color=color_vout)
ax1.tick_params(axis='y', labelcolor=color_vout)
ax1.set_xlim([0, 2.0])
ax1.set_ylim([0, 1000])
ax1.grid(True, alpha=0.3)

# Right axis: Vcp and Vota
ax2 = ax1.twinx()
ax2.plot(t_us, vcp_V, color=color_vcp, linewidth=1.8, linestyle='--',
         label='$V_{cp}$ (V, axe droite)', alpha=0.85)
ax2.plot(t_us, vota_V, color=color_vota, linewidth=1.5, linestyle='-.',
         label='$V_{ota}$ (V, axe droite)', alpha=0.75)
ax2.set_ylabel('$V_{cp}$, $V_{ota}$ (V)', fontsize=11, color='purple')
ax2.tick_params(axis='y', labelcolor='purple')
ax2.set_ylim([-0.5, 3.0])

# Annotate Vcp steady state
vcp_ss = np.mean(vcp_V[int(len(t_us)*0.7):])
ax2.axhline(vcp_ss, color=color_vcp, linestyle=':', linewidth=1, alpha=0.5)
ax2.text(1.85, vcp_ss + 0.07, f'$V_{{cp}}$={vcp_ss:.2f}V', fontsize=8,
         color=color_vcp, ha='right')

# Legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='lower right',
           ncol=2)

ax1.set_title('Démarrage du LDO Inverseur SKY130 — Design RL step 727\n'
              '($V_{dd}$=1.8V, $I_L$=10mA, coin TT, T=27°C)',
              fontsize=11, fontweight='bold')

plt.tight_layout()
out = os.path.join(FIG_DIR, 'startup.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"Saved: {out}")
print(f"Vout steady state: {ss_val:.1f} mV")
print(f"Vcp steady state:  {vcp_ss:.2f} V")
if len(settled_idx) > 0:
    print(f"Settling time:     {t_s:.3f} µs")
plt.close()
