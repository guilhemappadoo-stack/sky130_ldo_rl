cat << 'EOF' > plot_live.py
import matplotlib.pyplot as plt
import pandas as pd
import time
import os
import glob

def get_latest_csv():
    # Cherche le fichier CSV le plus récent dans le dossier python
    search_path = os.path.join(os.getcwd(), "*.csv")
    # Si le script est lancé depuis la racine, on regarde dans python/
    if not glob.glob(search_path):
        search_path = os.path.join(os.getcwd(), "python", "*.csv")
    
    files = glob.glob(search_path)
    if not files: return None
    return max(files, key=os.path.getmtime)

plt.ion()
fig, ax = plt.subplots(figsize=(10, 6))

print("📡 Radar activé : En attente du fichier 'suivi_stage.csv'...")

while True:
    try:
        csv_file = get_latest_csv()
        if csv_file:
            try:
                # Lecture intelligente avec Pandas (il reconnait les titres tout seul)
                df = pd.read_csv(csv_file, on_bad_lines='skip')
                
                # On vérifie si la colonne 'Reward' existe bien
                if 'Reward' in df.columns and len(df) > 1:
                    rewards = df['Reward']
                    steps = df['Step'] if 'Step' in df.columns else range(len(df))

                    ax.clear()
                    
                    # 1. La courbe brute (en bleu clair transparent)
                    ax.plot(steps, rewards, label='Reward Instantané', color='lightblue', alpha=0.6)
                    
                    # 2. La moyenne mobile (Lissage sur 50 essais) -> La courbe rouge "Tendance"
                    if len(df) > 50:
                        rolling_avg = rewards.rolling(window=50).mean()
                        ax.plot(steps, rolling_avg, label='Moyenne (Tendance)', color='red', linewidth=2)

                    ax.set_title(f"🚀 Entraînement en cours : {len(df)} épisodes", fontsize=14)
                    ax.set_xlabel("Nombre d'essais")
                    ax.set_ylabel("Score (Reward)")
                    ax.legend(loc='lower right')
                    ax.grid(True, linestyle='--', alpha=0.7)
                    
                    # Petit rafraîchissement
                    plt.pause(2)
                else:
                    # Si le fichier est vide ou en cours de création
                    time.sleep(1)
            except Exception as e:
                # Si le fichier est verrouillé par l'écriture, on attend
                time.sleep(1)
        else:
            time.sleep(2)
    except KeyboardInterrupt:
        print("\n🛑 Arrêt du monitoring.")
        break
EOF