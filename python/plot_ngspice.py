#!/usr/bin/env python3
"""
Visualisation des résultats de simulation ngspice pour le LDO SKY130.
Lance ce script depuis le dossier python/ :
    python plot_ngspice.py
"""

import numpy as np
import matplotlib.pyplot as plt
import os

SIM_DIR = os.path.join(os.path.dirname(__file__), "simulations")

def load(filename):
    """Charge un fichier wrdata ngspice (ASCII, espace-séparé, sans header)."""
    path = os.path.join(SIM_DIR, filename)
    return np.loadtxt(path)

def plot_dc():
    """DC sweep : Vdd vs Vreg (régulation de ligne)."""
    d = load("ldo_tb_dc")
    vdd, vreg = d[:, 0], d[:, 1]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(vdd, vreg, color="steelblue")
    ax.set_xlabel("Vdd (V)")
    ax.set_ylabel("Vreg (V)")
    ax.set_title("DC Sweep — Régulation de ligne")
    ax.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()

def settling_time(t_us, v, t_step_us, v_final, t_end_us, tolerance=0.01):
    """
    Calcule le temps de stabilisation après un saut.
    Retourne le temps (en µs) à partir du saut jusqu'à ce que Vreg
    reste dans la bande ±tolerance*100% autour de v_final.
    """
    band = tolerance * abs(v_final)
    mask = (t_us >= t_step_us) & (t_us <= t_end_us)
    t_after = t_us[mask]
    v_after = v[mask]

    out_of_band = np.where(np.abs(v_after - v_final) > band)[0]
    if len(out_of_band) == 0:
        return 0.0  # déjà dans la bande dès le début
    last_out = out_of_band[-1]
    if last_out + 1 >= len(t_after):
        return None  # n'a pas convergé dans la fenêtre
    return t_after[last_out + 1] - t_step_us


def plot_load_reg():
    """Transitoire : régulation de charge + calcul des temps de stabilisation."""
    d = load("ldo_tb_load_reg")
    t, vreg = d[:, 0] * 1e6, d[:, 1]  # temps en µs

    # Tensions stables mesurées sur les plateaux
    v_high = np.mean(vreg[(t > 30) & (t < 48)])   # stable @ charge max (10mA)
    v_low  = np.mean(vreg[(t > 80) & (t < 100)])  # stable @ charge min (10µA)

    undershoot = vreg.min() - v_high
    overshoot  = vreg.max() - v_low

    ts_under = settling_time(t, vreg, t_step_us=0.0,  v_final=v_high, t_end_us=49.0)
    ts_over  = settling_time(t, vreg, t_step_us=50.0, v_final=v_low,  t_end_us=100.0)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(t, vreg, color="darkorange", linewidth=1.2, label="Vreg")

    # Bandes de stabilisation ±1% pour chaque plateau
    for v_ref, color in [(v_high, "steelblue"), (v_low, "green")]:
        band = 0.01 * abs(v_ref)
        ax.axhline(v_ref + band, color=color, linestyle="--", linewidth=0.7, alpha=0.7)
        ax.axhline(v_ref - band, color=color, linestyle="--", linewidth=0.7, alpha=0.7)
        ax.axhline(v_ref, color=color, linestyle=":", linewidth=0.8, alpha=0.9)

    # Annotations undershoot / overshoot
    ax.annotate(f"Undershoot\n{undershoot*1000:.1f} mV",
                xy=(t[np.argmin(vreg)], vreg.min()),
                xytext=(4, 1.35), arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax.annotate(f"Overshoot\n+{overshoot*1000:.1f} mV",
                xy=(t[np.argmax(vreg)], vreg.max()),
                xytext=(56, 1.93), arrowprops=dict(arrowstyle="->"), fontsize=9)

    title = "Transitoire — Régulation de charge   (critère ±1%)\n"
    if ts_under is not None:
        title += f"Ts↑ (10µA→10mA) = {ts_under:.2f} µs     "
    if ts_over is not None:
        title += f"Ts↓ (10mA→10µA) = {ts_over:.2f} µs"

    ax.set_xlabel("Temps (µs)")
    ax.set_ylabel("Vreg (V)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()

    # Affichage console
    print("=== Temps de réponse LDO ===")
    print(f"  V stable charge max (10mA) : {v_high:.4f} V")
    print(f"  V stable charge min (10µA) : {v_low:.4f} V")
    print(f"  Régulation de charge       : {abs(v_low-v_high)*1000:.2f} mV")
    print(f"  Undershoot                 : {undershoot*1000:.2f} mV")
    print(f"  Overshoot                  : +{overshoot*1000:.2f} mV")
    if ts_under is not None:
        print(f"  Ts saut montant (10µA→10mA): {ts_under:.3f} µs  (±1%)")
    if ts_over is not None:
        print(f"  Ts saut descend (10mA→10µA): {ts_over:.3f} µs  (±1%)")

def plot_loop_gain():
    """Bode du gain de boucle (Tian) : charge min et max."""
    dmin = load("ldo_tb_loop_gain_minload")
    dmax = load("ldo_tb_loop_gain_maxload")

    # Colonnes : freq | mag | freq | phase(deg)
    freq_min, mag_min, phase_min = dmin[:, 0], dmin[:, 1], dmin[:, 3]
    freq_max, mag_max, phase_max = dmax[:, 0], dmax[:, 1], dmax[:, 3]

    # Convertir magnitude linéaire → dB
    mag_min_db = 20 * np.log10(np.abs(mag_min) + 1e-30)
    mag_max_db = 20 * np.log10(np.abs(mag_max) + 1e-30)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    fig.suptitle("Gain de boucle (méthode Tian)", fontsize=13)

    ax1.semilogx(freq_min, mag_min_db, label="Charge min (10 µA)", color="royalblue")
    ax1.semilogx(freq_max, mag_max_db, label="Charge max (10 mA)", color="crimson", linestyle="--")
    ax1.axhline(0, color="gray", linewidth=0.8)
    ax1.set_ylabel("Magnitude (dB)")
    ax1.legend()
    ax1.grid(True, which="both", linestyle="--", alpha=0.6)

    ax2.semilogx(freq_min, phase_min, color="royalblue")
    ax2.semilogx(freq_max, phase_max, color="crimson", linestyle="--")
    ax2.axhline(-180, color="gray", linewidth=0.8)
    ax2.set_xlabel("Fréquence (Hz)")
    ax2.set_ylabel("Phase (°)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.6)

    fig.tight_layout()

def plot_psrr():
    """PSRR (Power Supply Rejection Ratio) : charge min et max."""
    dmin = load("ldo_tb_psrr_minload")
    dmax = load("ldo_tb_psrr_maxload")

    # Colonnes : freq | mag | freq | phase(deg)
    freq_min, mag_min = dmin[:, 0], dmin[:, 1]
    freq_max, mag_max = dmax[:, 0], dmax[:, 1]

    psrr_min_db = 20 * np.log10(np.abs(mag_min) + 1e-30)
    psrr_max_db = 20 * np.log10(np.abs(mag_max) + 1e-30)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.semilogx(freq_min, psrr_min_db, label="Charge min (10 µA)", color="royalblue")
    ax.semilogx(freq_max, psrr_max_db, label="Charge max (10 mA)", color="crimson", linestyle="--")
    ax.set_xlabel("Fréquence (Hz)")
    ax.set_ylabel("PSRR (dB)")
    ax.set_title("PSRR — Rejection du bruit d'alimentation")
    ax.legend()
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    fig.tight_layout()

if __name__ == "__main__":
    plot_dc()
    plot_load_reg()
    plot_loop_gain()
    plot_psrr()
    plt.show()
