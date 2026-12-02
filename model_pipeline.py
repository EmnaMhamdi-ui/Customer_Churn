import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


def prepare_data(data_filename):
    """
    Charger et préparer les données pour le Machine Learning.
    """

    # 1. Charger le dataset
    df = pd.read_csv(data_filename)

    # 2. Encoder la colonne Gender
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # 3. Supprimer les colonnes inutiles
    columns_to_drop = ["Surname", "Geography"]
    df = df.drop(columns_to_drop, axis=1)

    # 4. Séparer les variables explicatives et la cible
    X = df.drop(["Exited"], axis=1)
    y = df["Exited"]

    # 5. Supprimer les identifiants
    X = X.drop(columns=["RowNumber", "CustomerId"])

    # 6. Diviser les données en train et test
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train):
    """
    Entraîner le modèle Random Forest.
    """

    # Créer le modèle
    model = RandomForestClassifier(n_estimators=100, random_state=42)

    # Entraîner le modèle
    model.fit(x_train, y_train)

    return model


def evaluate_model(model, x_test, y_test):
    """
    Évaluer les performances du modèle.
    """

    # Effectuer les prédictions
    y_pred = model.predict(x_test)

    # Calculer l'accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy score:", accuracy * 100, "%")

    # Calculer la matrice de confusion
    matrix = confusion_matrix(y_test, y_pred)

    print("Confusion Matrix:")
    print(matrix)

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


def predict_model(model, features: dict):
    """
    Prédire si un client va quitter la banque (1) ou non (0).
    """

    data = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    return int(model.predict(data)[0])
