# evaluate_model.py
import json
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

def main(model_path="model.pkl"):
    # Load model and test data
    model = joblib.load(model_path)
    X_test = pd.read_csv("X_test.csv")
    y_test = pd.read_csv("y_test.csv")["target"].values

    # Predict and evaluate
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred))
    }

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Evaluation metrics saved to metrics.json")
    print(metrics)

if __name__ == "__main__":
    main()
