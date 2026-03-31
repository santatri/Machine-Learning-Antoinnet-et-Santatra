import json

def fix_notebook():
    path = "c:/Users/ACER/Desktop/ml/notebook.ipynb"
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
        
    src = d['cells'][0]['source']
    new_src = []
    
    for line in src:
        if "# ---- Modèles avancés" in line:
            break
        new_src.append(line)
        
    new_src.extend([
        "# ---- Modèles avancés (Random Forest) ----\n",
        "rf_win = RandomForestClassifier(n_estimators=100)\n",
        "rf_win.fit(X_train, y_train)\n",
        "\n",
        "X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X, y_draw, test_size=0.2)\n",
        "rf_draw = RandomForestClassifier(n_estimators=100)\n",
        "rf_draw.fit(X_train_d, y_train_d)\n",
        "\n",
        "# Sauvegarde\n",
        "import pickle\n",
        "import os\n",
        "os.makedirs(\"models\", exist_ok=True)\n",
        "pickle.dump(rf_win, open(\"models/rf_x_wins.pkl\", \"wb\"))\n",
        "pickle.dump(rf_draw, open(\"models/rf_is_draw.pkl\", \"wb\"))"
    ])
    
    d['cells'][0]['source'] = new_src
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
        
    print("Notebook updated.")

if __name__ == "__main__":
    fix_notebook()
