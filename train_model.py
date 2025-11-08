# train_model.py
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def main(save_path="model.pkl"):
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target

    # simple train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # train random forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    # save model and optionally test set for evaluation
    joblib.dump(rf, save_path)
    # save test set for evaluation step
    X_test.to_csv("X_test.csv", index=False)
    pd.Series(y_test).to_csv("y_test.csv", index=False, header=["target"])
    print("Model trained and saved to", save_path)

if __name__ == "__main__":
    main()
