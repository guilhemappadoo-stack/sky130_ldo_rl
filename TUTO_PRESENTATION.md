# Présentation du travail de la semaine
## À présenter au maître de stage

---

## 1. Le projet en résumé

On part du code open-source de Zonghao Li (Université de Toronto) qui utilise :
- **ngspice** : simulateur de circuits électroniques (SPICE)
- **Python** : agent RL (DDPG) + réseau de neurones graphique (RGCN)
- **PDK SKY130** : technologie de fabrication open-source de SkyWater

L'agent RL choisit les dimensions des transistors (W, L, M) du LDO, lance une simulation ngspice, lit les résultats, calcule une récompense, et recommence jusqu'à optimiser les performances.

---

## 2. Visualisation des courbes ngspice (`plot_ngspice.py`)

Un script Python (`plot_ngspice.py`) qui relit les fichiers de sortie ngspice et trace 4 graphes :

**Figure 1 — DC Sweep**
- Axe X : Vdd (tension alimentation) de 1V à 3V
- Axe Y : Vreg (tension de sortie)
- Ce qu'on voit : le plateau de régulation → le LDO maintient 1,8V tant que Vdd > ~2V

**Figure 2 — Régulation de charge (transitoire)**
- Axe X : temps en µs
- Axe Y : Vreg en V
- Le courant de charge saute de 10µA à 10mA à t=0, puis revient à t=50µs
- On voit l'undershoot et l'overshoot

**Figure 3 — Gain de boucle (méthode Tian)**
- Diagramme de Bode : magnitude (dB) + phase (°)
- Deux courbes : charge min (10µA) et charge max (10mA)
- Permet de lire la marge de phase et la fréquence de coupure

**Figure 4 — PSRR**
- Rejet du bruit d'alimentation en fréquence
- ~-30 dB à basse fréquence, se dégrade au-delà de 10 MHz

---

## 3. Mesure du temps de réponse

### Définition
Le temps de réponse (Ts) est le temps que met Vreg à revenir dans une bande de ±1% autour de sa valeur stable après un saut de charge.

### Méthode
1. On identifie les deux tensions stables :
   - V_stable charge max (10mA) = **1,7736 V**
   - V_stable charge min (10µA) = **1,8036 V**
2. On cherche le dernier instant où Vreg est encore hors de la bande ±1%
3. Le point suivant = temps de stabilisation

### Résultats
| Paramètre | Valeur |
|---|---|
| Régulation de charge ΔV | 30,04 mV |
| Undershoot (10µA→10mA) | -501,89 mV |
| Overshoot (10mA→10µA) | +196,00 mV |
| **Ts saut montant** | **11,54 µs** |
| **Ts saut descendant** | **27,38 µs** |

---

## 4. PMIC avec modèle CPU (`pmic_cpu_tb.spice`)

### Objectif
Simuler le LDO dans un contexte système réaliste : alimenter un CPU dont la consommation varie.

### Modèle CPU utilisé
Une source de courant PWL (linéaire par morceaux) reproduit les états de consommation :

| Temps | État | Courant |
|---|---|---|
| 0 → 50µs | Veille (idle) | 0,5 mA |
| 50 → 100µs | Calcul normal | 5 mA |
| 100 → 130µs | Burst (interruption) | 10 mA |
| 130 → 200µs | Calcul normal | 5 mA |
| 200 → 250µs | Veille | 0,5 mA |

Un condensateur de découplage de 100 nF a été ajouté (typique d'un PCB réel).

### Résultats
- En régime permanent : Vreg ≈ 1,80 V → le LDO régule bien
- Lors des sauts de courant : undershoot de -390 mV et overshoot de +156 mV
- **Conclusion :** Le LDO est correct en régime établi mais les transitoires rapides restent le point faible → c'est exactement ce que l'agent RL cherche à optimiser

---

## 5. Current mirror NMOS (`current_mirror_tb.spice`)

### Qu'est-ce qu'un current mirror ?
Un circuit à 2 transistors qui reproduit un courant de référence dans une autre branche.
- **M1** (référence) : connecté en diode (Vgs = Vds), fixe la tension de grille
- **M2** (miroir) : même Vgs que M1 → reproduit le même courant

C'est un composant fondamental des circuits analogiques. Dans le LDO étudié, M3 et M4 du diff_pair forment un current mirror PMOS.

### Simulation réalisée
- Transistors : sky130_fd_pr__nfet_01v8, W=1µm, L=1µm
- Courant de référence : Iref = 100 µA
- Analyse DC : sweep de Vout de 0V à 1,8V

### Résultats
- **Zone linéaire** (Vout < 0,4V) : Iout monte de 0 à 100µA → miroir non fonctionnel
- **Zone de saturation** (Vout > 0,4V) : Iout ≈ 100µA constant → miroir reproduit Iref
- **Vdsat ≈ 0,4V** : tension minimale pour que le miroir fonctionne
- La légère pente en saturation = **effet Early** (résistance de sortie finie)

---

## 6. Ce qui reste à faire (suite du stage)

- Améliorer les performances de l'agent RL (reward actuellement à -0,14)
- Tester d'autres topologies de LDO (folded cascode déjà présent dans le code)
- Appliquer la méthode à l'optimisation des transmissions de courant dans les cartes électroniques (objectif final du stage)

---

## Fichiers clés à montrer

| Fichier | Rôle |
|---|---|
| `python/plot_ngspice.py` | Visualisation des 4 courbes |
| `python/simulations/pmic_cpu_tb.spice` | Testbench PMIC+CPU |
| `python/simulations/current_mirror_tb.spice` | Testbench current mirror |
| `rapport_stage.tex` | Rapport LaTeX avec tout documenté |
