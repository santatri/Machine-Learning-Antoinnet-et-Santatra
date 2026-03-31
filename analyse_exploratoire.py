import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def main():
    # 1. Chargement des données
    csv_path = "ressources/dataset.csv"
    if not os.path.exists(csv_path):
        print(f"Le fichier {csv_path} est introuvable. Veuillez exécuter generator.py d'abord.")
        return
        
    df = pd.read_csv(csv_path)
    print(f"Dataset chargé avec succès : {df.shape[0]} lignes et {df.shape[1]} colonnes.")
    
    # Création du dossier d'export
    os.makedirs("analyses", exist_ok=True)
    
    # Configuration du style Seaborn
    sns.set_theme(style="whitegrid", palette="muted")
    
    # 2. Distribution des classes cibles (Victoire X vs Match Nul)
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    sns.countplot(x='x_wins', data=df, hue='x_wins', palette='Set2', legend=False)
    plt.title('Distribution de x_wins (Victoire de X)')
    plt.xlabel('x_wins (1 = Victoire, 0 = Autre)')
    plt.ylabel('Nombre de parties')
    
    plt.subplot(1, 2, 2)
    sns.countplot(x='is_draw', data=df, hue='is_draw', palette='Set1', legend=False)
    plt.title('Distribution de is_draw (Match Nul)')
    plt.xlabel('is_draw (1 = Nul, 0 = Autre)')
    plt.ylabel('Nombre de parties')
    
    plt.tight_layout()
    plt.savefig('analyses/1_distribution_classes.png', dpi=300)
    print("Graphique 1 : analyses/1_distribution_classes.png généré.")
    plt.close()
    
    # 3. Matrice de corrélation
    plt.figure(figsize=(12, 10))
    # On calcule la corrélation uniquement sur les variables numériques
    corr_matrix = df.corr()
    
    # Affichage avec une heatmap seaborn
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', vmin=-1, vmax=1, center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .7})
    
    plt.title('Matrice de Corrélation des Features (Cases du Plateau vs Cibles)', fontsize=16)
    plt.tight_layout()
    plt.savefig('analyses/2_matrice_correlation.png', dpi=300)
    print("Graphique 2 : analyses/2_matrice_correlation.png généré.")
    plt.close()

    # 4. Importance des cases pour la victoire de X
    # On regarde la moyenne de présence (X ou O) quand X gagne vs quand X perd
    features_x = [col for col in df.columns if col.endswith('_x')]
    
    # Melt dataframe pour seaborn
    df_melted = df.melt(id_vars=['x_wins'], value_vars=features_x, var_name='Case_X', value_name='Presence')
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x='Case_X', y='Presence', hue='x_wins', data=df_melted, errorbar=None, palette="viridis")
    plt.title("Taux d'occupation des cases par X (En cas de Victoire vs Non-victoire)", fontsize=14)
    plt.xlabel("Cases occupées par X")
    plt.ylabel("Fréquence d'occupation moyenne")
    plt.legend(title="Victoire X (x_wins)", loc="upper right")
    plt.tight_layout()
    plt.savefig('analyses/3_importance_cases_x.png', dpi=300)
    print("Graphique 3 : analyses/3_importance_cases_x.png généré.")
    plt.close()
    
    # 5. Proportion de X et O par case
    # Reformatage des données pour sommer le nombre d'occupations
    counts = []
    for i in range(9):
        cx = df[f'c{i}_x'].sum()
        co = df[f'c{i}_o'].sum()
        empty = len(df) - (cx + co)
        counts.append({'Case': f'c{i}', 'X': cx, 'O': co, 'Vide': empty})
        
    df_counts = pd.DataFrame(counts)
    df_counts.set_index('Case').plot(kind='bar', stacked=True, figsize=(10, 6), colormap='Set2')
    plt.title("Occupation globale des cases (X, O, Vide)")
    plt.xlabel("Cases")
    plt.ylabel("Nombre total d'occupations")
    plt.legend(title="Symbole", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('analyses/4_occupation_globale.png', dpi=300)
    print("Graphique 4 : analyses/4_occupation_globale.png généré.")
    plt.close()
    
    print("\n✅ Analyse exploratoire terminée ! Les graphiques ont été sauvegardés dans le dossier 'analyses/'.")

if __name__ == "__main__":
    main()
