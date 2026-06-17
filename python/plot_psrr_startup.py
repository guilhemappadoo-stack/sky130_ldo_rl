#!/usr/bin/env python3
"""Plot PSRR curve and startup transient for the report."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

SIM_DIR = os.path.join(os.path.dirname(__file__), 'simulations')
OUT_DIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. PSRR vs frequency ──────────────────────────────────────────────────────
psrr_data = np.loadtxt(os.path.join(SIM_DIR, 'inverter_ldo_tb_psrr'))
freq      = psrr_data[:, 0]
psrr_lin  = psrr_data[:, 1]   # |Vout_ac / Vdd_ac| linear
psrr_dB   = -20 * np.log10(psrr_lin)   # PSRR > 0 dB = rejection

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Inverter-based Capless LDO SKY130 — Best Design (step 727, coin TT)',
             fontsize=11, fontweight='bold')

ax = axes[0]
ax.semilogx(freq, psrr_dB, color='#2196F3', linewidth=2)
ax.set_xlabel('Fréquence (Hz)', fontsize=11)
ax.set_ylabel('PSRR (dB)', fontsize=11)
ax.set_title('PSRR vs Fréquence', fontsize=11)
ax.grid(True, which='both', alpha=0.3)
ax.set_xlim([1e3, 1e9])

# Annotate key points
for f_target, label in [(1e3, '1 kHz'), (1e5, '100 kHz'), (1e6, '1 MHz')]:
    idx = np.argmin(np.abs(freq - f_target))
    val = psrr_dB[idx]
    ax.annotate(f'{val:.1f} dB\n@ {label}',
                xy=(freq[idx], val), xytext=(freq[idx]*3, val - 3),
                fontsize=8, color='#1565C0',
                arrowprops=dict(arrowstyle='->', color='#1565C0', lw=1))
    ax.plot(freq[idx], val, 'o', color='#1565C0', markersize=5)

# ── 2. Startup transient ──────────────────────────────────────────────────────
startup = np.loadtxt(os.path.join(SIM_DIR, 'inverter_ldo_tb_startup'))
# Columns: t_vout, vout, t_vcp, vcp, t_vota, vota
t_us   = startup[:, 0] * 1e6
vout_V = startup[:, 1]
vcp_V  = startup[:, 3]
vota_V = startup[:, 5]

ax2 = axes[1]
ax2.plot(t_us, vout_V * 1000, color='#4CAF50', linewidth=2, label='$V_{out}$')
ax2.axhline(806, color='#FF9800', linestyle='--', linewidth=1.2, label='$V_{ref}$ = 806 mV')
ax2.axhline(826, color='#FF9800', linestyle=':', linewidth=0.8, alpha=0.6, label='±20 mV')
ax2.axhline(786, color='#FF9800', linestyle=':', linewidth=0.8, alpha=0.6)

ax2_r = ax2.twinx()
ax2_r.plot(t_us, vcp_V, color='#9C27B0', linewidth=1.5, linestyle='--', label='$V_{cp}$', alpha=0.7)
ax2_r.set_ylabel('$V_{cp}$ (V)', fontsize=10, color='#9C27B0')
ax2_r.tick_params(axis='y', labelcolor='#9C27B0')

ax2.set_xlabel('Temps (µs)', fontsize=11)
ax2.set_ylabel('$V_{out}$ (mV)', fontsize=11)
ax2.set_title('Démarrage (Startup) — $I_L$ = 10 mA', fontsize=11)
ax2.set_xlim([0, 2])
ax2.grid(True, alpha=0.3)

# Combine legends
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_r.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='lower right')

# Settling time annotation
ss_vout = np.mean(vout_V[int(len(t_us)*0.75):]) * 1000
t_settle_idx = np.where((vout_V * 1000 >= ss_vout * 0.99) &
                         (vout_V * 1000 <= ss_vout * 1.01))[0]
if len(t_settle_idx) > 0:
    t_settle = t_us[t_settle_idx[0]]
    ax2.axvline(t_settle, color='red', linestyle=':', linewidth=1.2, alpha=0.7)
    ax2.text(t_settle + 0.05, 200,
             f'Settled\n@ {t_settle:.2f} µs', fontsize=8, color='red')

plt.tight_layout()
out_path = os.path.join(OUT_DIR, 'psrr_startup.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved: {out_path}")
plt.close()

# ── 3. PSRR standalone for report ────────────────────────────────────────────
fig2, ax3 = plt.subplots(figsize=(7, 4))
ax3.semilogx(freq, psrr_dB, color='#2196F3', linewidth=2.5)
ax3.set_xlabel('Fréquence (Hz)', fontsize=12)
ax3.set_ylabel('PSRR (dB)', fontsize=12)
ax3.set_title('PSRR vs Fréquence — LDO Inverseur SKY130 (step 727, TT)', fontsize=11)
ax3.grid(True, which='both', alpha=0.35)
ax3.set_xlim([1e3, 1e9])
for f_target, label in [(1e3, '1 kHz'), (1e5, '100 kHz'), (1e6, '1 MHz'), (1e8, '100 MHz')]:
    idx = np.argmin(np.abs(freq - f_target))
    val = psrr_dB[idx]
    ax3.plot(freq[idx], val, 'o', color='#1565C0', markersize=6, zorder=5)

psrr_1k   = psrr_dB[np.argmin(np.abs(freq - 1e3))]
psrr_100k = psrr_dB[np.argmin(np.abs(freq - 1e5))]
psrr_1M   = psrr_dB[np.argmin(np.abs(freq - 1e6))]
ax3.text(0.02, 0.05,
         f'PSRR @ 1 kHz  = {psrr_1k:.1f} dB\n'
         f'PSRR @ 100 kHz = {psrr_100k:.1f} dB\n'
         f'PSRR @ 1 MHz   = {psrr_1M:.1f} dB',
         transform=ax3.transAxes, fontsize=10,
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.4))
plt.tight_layout()
out2 = os.path.join(OUT_DIR, 'psrr_curve.png')
plt.savefig(out2, dpi=150, bbox_inches='tight')
print(f"Saved: {out2}")
plt.close()

print("\nKey PSRR values:")
print(f"  1 kHz   : {psrr_1k:.2f} dB")
print(f"  100 kHz : {psrr_100k:.2f} dB")
print(f"  1 MHz   : {psrr_1M:.2f} dB")
