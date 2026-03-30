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

def plot_load_reg():
    """Transitoire : régulation de charge (Vreg vs temps)."""
    d = load("ldo_tb_load_reg")
    t, vreg = d[:, 0] * 1e6, d[:, 1]  # temps en µs

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, vreg, color="darkorange")
    ax.set_xlabel("Temps (µs)")
    ax.set_ylabel("Vreg (V)")
    ax.set_title("Transitoire — Régulation de charge")
    ax.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()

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
