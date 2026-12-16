import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

DATA_PATH = Path("data/ai4i2020.csv")
MODEL_PATH = "model.joblib"
CONFIG_PATH = "best_config.json"

FEATURE_COLUMNS = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min"
]

RENAME_COLUMNS = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min"
}

def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.rename(columns=RENAME_COLUMNS)

    X = df[FEATURE_COLUMNS]
    y = df["Machine failure"]

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

def train_model(X_train, y_train):
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    model = RandomForestClassifier(**config)
    model.fit(X_train, y_train)
    return model

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()

    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")

    joblib.dump(model, MODEL_PATH)

    with open("metrics.json", "w") as f:
        json.dump({
            "accuracy": round(accuracy, 4),
            "f1_score": round(f1, 4)
        }, f, indent=2)
