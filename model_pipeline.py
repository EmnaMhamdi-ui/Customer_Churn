import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ------------------------- Configuration MLflow ----------------------------
BASE_DIR = Path(__file__).resolve().parent
mlflow.set_tracking_uri(f"sqlite:///{BASE_DIR / 'mlflow.db'}")
mlflow.set_experiment("Customer_Churn")

FEATURE_COLUMNS = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def prepare_data(data_filename):
    """
    Charger et préparer les données pour le Machine Learning.
    """

    df = pd.read_csv(data_filename)

    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    columns_to_drop = ["Surname", "Geography"]
    df = df.drop(columns_to_drop, axis=1)

    X = df.drop(["Exited"], axis=1)
    y = df["Exited"]

    X = X.drop(columns=["RowNumber", "CustomerId"])

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """
    Entraîner le modèle Random Forest et le suivre avec MLflow.
    """

    with mlflow.start_run(run_name="train"):
        # Hyperparamètres
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("n_train_samples", len(x_train))

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
        )
        model.fit(x_train, y_train)

        # Métrique sur le jeu d'entraînement
        mlflow.log_metric("train_accuracy", model.score(x_train, y_train))

        # Enregistrement du modèle
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    return model


def evaluate_model(model, x_test, y_test):
    """
    Évaluer les performances du modèle et les suivre avec MLflow.
    """

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy score:", accuracy * 100, "%")

    matrix = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(matrix)

    with mlflow.start_run(run_name="evaluate"):
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision_score(y_test, y_pred, zero_division=0))
        mlflow.log_metric("recall", recall_score(y_test, y_pred, zero_division=0))
        mlflow.log_metric("f1_score", f1_score(y_test, y_pred, zero_division=0))

        # Artefact : matrice de confusion
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "confusion_matrix.txt"
            path.write_text(str(matrix))
            mlflow.log_artifact(str(path))

    return accuracy, matrix


def save_model(model, filename="classifier.joblib"):
    """
    Sauvegarder le modèle entraîné.
    """

    joblib.dump(model, filename)

    print("Model saved successfully!")


def load_model(filename="classifier.joblib"):
    """
    Charger un modèle sauvegardé.
    """

    model = joblib.load(filename)

    print("Model loaded successfully!")

    return model


def predict_model(model, features: dict):
    """
    Prédire si un client va quitter la banque (1) ou non (0).
    """

    data = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    return int(model.predict(data)[0])
