# Modifications par rapport au code original

Repo original : https://github.com/ChrisZonghaoLi/sky130_ldo_rl

## 1. `python/ddpg.py` — Logging CSV automatique

**Ajout de `import os`** en haut du fichier.

**Dans la boucle d'entraînement** (après `step(action)`) : ajout d'un bloc "Espion CSV V4" qui écrit à chaque step dans `suivi_stage.csv` :
- Colonnes : Step, Episode, Reward, Action_0...Action_N, + toutes les clés du dict `info` (Iq, Vdrop, PSRR, etc.)
- Crée le header automatiquement si le fichier n'existe pas
- Entouré d'un try/except pour ne pas bloquer l'entraînement en cas d'erreur d'écriture

**`plt.show()` commenté** à la fin de la méthode de plot (évite blocage en mode headless).

## 2. `python/ldo.py` — Protection anti-crash dans `_get_info()`

**Problème original** : si ngspice crashait ou retournait des données vides, le code plantait avec une exception non gérée, arrêtant l'entraînement.

**Solution** : chaque bloc de calcul de performance est encapsulé dans un `try/except` avec une valeur par défaut "catastrophique" :
- DC (Vdrop) → défaut `10.0 V` si crash
- Load regulation → défaut `10.0 V`
- PSRR max/min load → défaut `10.0` (linéaire, = +20 dB, très mauvais)
- Phase margin max/min load → défaut `0°`

**Protection supplémentaire sur les index** : vérification `len(data)` avant slicing pour éviter les IndexError.

**Restructuration** : le code a été réorganisé en 6 blocs numérotés et commentés (DC, Load Reg, PSRR max, PSRR min, PM max, PM min) pour plus de lisibilité.

## 3. Fichiers SPICE (`python/simulations/`)

Modifications mineures dans :
- `ldo_tb.spice`, `ldo_tb_analysis.spice`, `ldo_tb_vars.spice`
- `ldo_tb_stb.spice`, `ldo_tb_stb_middlebrook.spice`
- `ldo_folded_cascode_tb.spice`, `ldo_folded_cascode_tb_analysis.spice`

Les changements sont probablement des ajustements de paramètres (W, L, M des transistors) suite aux runs de l'agent RL.

## 4. Nouveaux fichiers ajoutés

- `python/plot_live.py` : monitoring en temps réel du CSV `suivi_stage.csv` (matplotlib ion)
- `python/plot_ngspice.py` : visualisation des courbes ngspice (DC, load reg, loop gain, PSRR)
- `python/suivi_stage.csv` : historique des ~10 000 steps d'entraînement
- `python/saved_agents/`, `saved_weights/`, `saved_memories/` : agents entraînés (2 runs : 2026-02-10 reward=-0.29, 2026-02-12 reward=-0.14)
