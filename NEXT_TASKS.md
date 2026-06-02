# Prochaines tâches — inspirées du paper AUTOCIRCUIT-RL
## arxiv 2506.03122 — RL-Driven LLM for Automated Circuit Topology Generation

---

## Le paper en 2 phrases
Ce paper utilise un LLM + RL (PPO) pour **générer automatiquement des topologies** de circuits analogiques (pas seulement optimiser le sizing). C'est une étape au-dessus du projet actuel qui cherche les meilleures dimensions W/L pour une topologie fixée.

---

## Tâches concrètes à faire (par priorité)

### 🔴 Priorité haute — réutilise le travail de cette semaine

**1. Ajouter le settling time dans la reward**
- Le calcul du Ts est déjà fait dans `plot_ngspice.py`
- Il faut l'extraire dans `_get_info()` de `ldo.py` depuis `ldo_tb_load_reg`
- Ajouter une pénalité si Ts > seuil cible (ex: 5 µs)
- → L'agent optimisera directement la vitesse de réponse

**2. Réactiver la régulation de ligne dans la reward**
- Dans `ldo.py`, les calculs de line regulation sont commentés (~ligne 85-95)
- Les décommenter et ajouter les scores dans la reward totale
- → Spécification plus complète = meilleur LDO

---

### 🟡 Priorité moyenne — améliorations du framework RL

**3. Comparaison topologies : diff pair vs folded cascode**
- Les deux topologies existent déjà : `GraphLDO` et `GraphLDOFoldedCascode`
- Créer un script qui entraîne les deux et compare les résultats
- → Justifier quelle topologie est meilleure pour quelles specs

**4. PVT corners (Process-Voltage-Temperature)**
- Ajouter les corners `ss` (slow-slow) et `ff` (fast-fast) du PDK SKY130
- Utiliser le **pire cas** parmi les corners comme reward
- → Le LDO optimisé sera robuste en fabrication réelle

**5. Surrogate model pour réduire les simulations ngspice**
- Entraîner un MLP sur les données de `suivi_stage.csv` (~10 000 points)
- Utiliser ce modèle rapide pendant la phase d'exploration aléatoire
- → Beaucoup moins d'appels ngspice → entraînement plus rapide

---

### 🟢 Priorité basse — améliorations du réseau de neurones

**6. Corriger le for loop dans models.py**
- `Actor.forward()` et `Critic.forward()` itèrent sur le batch en Python
- Remplacer par `torch_geometric.data.Batch` pour du vrai parallélisme GPU
- → Entraînement plus rapide

**7. Attention pooling dans le RGCN**
- Remplacer `torch.flatten(x)` par `GlobalAttention` de PyG
- Le modèle apprend quels transistors sont les plus importants
- → Meilleure interprétabilité et potentiellement meilleures performances

**8. Benchmark RGCN vs GCN vs GAT vs MLP**
- `models.py` contient déjà toutes ces architectures
- Créer `benchmark.py` : même seed, même budget, comparer les courbes de reward
- → Valider que le RGCN est bien le meilleur choix

**9. Pre-training avec les données existantes**
- Faire du behavior cloning sur les meilleures transitions de `suivi_stage.csv`
- Utiliser ces poids comme point de départ pour le prochain entraînement
- → Convergence plus rapide, moins de simulations nécessaires

---

## Lien avec l'objectif final du stage
L'objectif final est d'optimiser les **transmissions de courant dans les cartes électroniques**. Les tâches 1, 2 et 4 sont les plus directement liées car elles améliorent la précision et la robustesse du LDO — composant central d'une PMIC réelle.
