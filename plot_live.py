import matplotlib.pyplot as plt
import pandas as pd
import time
import os
import glob

def get_latest_csv():
    # Cherche tous les CSV dans le dossier courant
    files = glob.glob("*.csv")
    if not files: return None
    # Trie par date de modification (le plus récent en dernier)
    return max(files, key=os.path.getmtime)

plt.ion() # Mode interactif
fig, ax = plt.subplots()

print("En attente des données... (Ctrl+C pour arrêter)")

while True:
    try:
        csv_file = get_latest_csv()
        
        if csv_file:
            # On lit le fichier sans entête
            try:
                # On essaie de lire. Si le fichier est vide ou corrompu (en cours d'écriture), on passe
                df = pd.read_csv(csv_file, header=None, on_bad_lines='skip')
            except:
                time.sleep(1)
                continue

            if len(df) > 1:
                # On suppose que le Reward est la 3ème colonne (index 2)
                # Si ton CSV a une autre structure, change le chiffre 2 ici
                rewards = df.iloc[:, 2] 
                
                ax.clear()
                ax.plot(rewards, label=f'Reward (Fichier: {csv_file})', color='blue')
                ax.set_title(f"Entraînement : {len(rewards)} essais")
                ax.set_xlabel("Essais")
                ax.set_ylabel("Reward")
                ax.grid(True)
                ax.legend()
                
                plt.pause(2) # Mise à jour toutes les 2 secondes
        else:
            print("Aucun fichier CSV trouvé...")
            time.sleep(2)
            
    except KeyboardInterrupt:
        print("Arrêt du monitoring.")
        break
    except Exception as e:
        print(f"Erreur : {e}")
        time.sleep(2)
