import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():

    # 1. Définir les arguments de la ligne de commande
    parser = argparse.ArgumentParser(description="Customer Churn Prediction Pipeline")

    parser.add_argument(
        "--data", default="Churn_Modelling.csv", help="Chemin du dataset"
    )

    parser.add_argument(
        "--model", default="classifier.joblib", help="Nom du fichier du modèle"
    )

    parser.add_argument(
        "--load", action="store_true", help="Charger un modèle déjà sauvegardé"
    )

    args = parser.parse_args()

    # 2. Préparer les données
    x_train, x_test, y_train, y_test = prepare_data(args.data)

    # 3. Entraîner ou charger le modèle
    if args.load:
        model = load_model(args.model)
    else:
        model = train_model(x_train, y_train)
        save_model(model, args.model)

    # 4. Évaluer le modèle
    evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
