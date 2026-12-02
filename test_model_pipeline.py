
import pandas as pd
import pytest
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def test_prepare_data(tmp_path):
    data = pd.DataFrame({
        "RowNumber": range(20),
        "CustomerId": range(100, 120),
        "Surname": ["Test"] * 20,
        "Geography": ["France"] * 20,
        "Gender": ["Male", "Female"] * 10,
        "CreditScore": [600] * 20,
        "Age": [30] * 20,
        "Tenure": [5] * 20,
        "Balance": [1000] * 20,
        "NumOfProducts": [2] * 20,
        "HasCrCard": [1] * 20,
        "IsActiveMember": [1] * 20,
        "EstimatedSalary": [50000] * 20,
        "Exited": [0, 1] * 10,
    })

    filename = tmp_path / "test.csv"
    data.to_csv(filename, index=False)

    x_train, x_test, y_train, y_test = prepare_data(str(filename))

    assert len(x_train) == 16
    assert len(x_test) == 4


def test_train_evaluate_save_load(tmp_path):
    x_train = pd.DataFrame({
        "Age": [20, 30, 40, 50, 25, 35],
        "Balance": [100, 200, 300, 400, 150, 250],
    })
    y_train = pd.Series([0, 0, 1, 1, 0, 1])

    model = train_model(x_train, y_train)

    accuracy, matrix = evaluate_model(
        model, x_train, y_train
    )

    assert 0 <= accuracy <= 1
    assert matrix.shape == (2, 2)

    filename = tmp_path / "test_model.joblib"
    save_model(model, str(filename))

    loaded_model = load_model(str(filename))

    assert loaded_model is not None
    assert hasattr(loaded_model, "predict")
