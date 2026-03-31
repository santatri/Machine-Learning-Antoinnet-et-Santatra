import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import os

def main():
    print("Loading dataset...")
    df = pd.read_csv("ressources/dataset.csv")
    
    # Features and targets
    X = df.iloc[:, :-2]
    y_win = df['x_wins']
    y_draw = df['is_draw']
    
    print("Training models...")
    # Train x_wins model
    X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(X, y_win, test_size=0.2, random_state=42)
    rf_win = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_win.fit(X_train_w, y_train_w)
    acc_win = accuracy_score(y_test_w, rf_win.predict(X_test_w))
    print(f"rf_win Accuracy: {acc_win:.4f}")
    
    # Train is_draw model
    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X, y_draw, test_size=0.2, random_state=42)
    rf_draw = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_draw.fit(X_train_d, y_train_d)
    acc_draw = accuracy_score(y_test_d, rf_draw.predict(X_test_d))
    print(f"rf_draw Accuracy: {acc_draw:.4f}")
    
    # Ensure models directory exists
    os.makedirs("models", exist_ok=True)
    
    print("Saving models...")
    pickle.dump(rf_win, open("models/rf_x_wins.pkl", "wb"))
    pickle.dump(rf_draw, open("models/rf_is_draw.pkl", "wb"))
    
    print("Done! Models are saved successfully.")

if __name__ == "__main__":
    main()
