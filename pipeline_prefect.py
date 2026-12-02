import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
)

BASE_DIR = Path(__file__).resolve().parent

# -------------------------------
# 1. TASKS DE SUIVI DU CODE
# -------------------------------


@task(name="Install dependencies")
def install_dependencies():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="Format code")
def format_code():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "black",
            "main.py",
            "model_pipeline.py",
            "pipeline_prefect.py",
        ],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="Check code quality")
def check_code_quality():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pylint",
            "--errors-only",
            "main.py",
            "model_pipeline.py",
            "pipeline_prefect.py",
        ],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="Check code security")
def check_code_security():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-q",
            "-ll",
            "main.py",
            "model_pipeline.py",
            "pipeline_prefect.py",
        ],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="Run unit tests")
def run_unit_tests():
    subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=BASE_DIR,
        check=True,
    )


# -------------------------------
# 2. TASKS MACHINE LEARNING
# -------------------------------


@task(name="Prepare data")
def prepare_data_task():
    return prepare_data(str(BASE_DIR / "Churn_Modelling.csv"))


@task(name="Train model")
def train_model_task(data):
    x_train, x_test, y_train, y_test = data
    return train_model(x_train, y_train)


@task(name="Save model")
def save_model_task(model):
    save_model(model, str(BASE_DIR / "classifier.joblib"))


@task(name="Load model")
def load_model_task():
    return load_model(str(BASE_DIR / "classifier.joblib"))


@task(name="Evaluate model")
def evaluate_model_task(model, data):
    x_train, x_test, y_train, y_test = data
    return evaluate_model(model, x_test, y_test)


# -------------------------------
# 3. FLOW CODE
# -------------------------------


@flow(name="code")
def code():
    install_dependencies()
    format_code()
    check_code_quality()
    check_code_security()
    run_unit_tests()


# -------------------------------
# 4. FLOW TRAIN
# -------------------------------


@flow(name="train")
def train():
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)


# -------------------------------
# 5. FLOW EVALUATE
# -------------------------------


@flow(name="evaluate")
def evaluate():
    data = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, data)


# -------------------------------
# 6. FLOW ALL
# -------------------------------


@flow(name="all")
def all_pipeline():
    install_dependencies()
    format_code()
    check_code_quality()
    check_code_security()
    run_unit_tests()

    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)
    evaluate_model_task(model, data)


# -------------------------------
# 7. EXECUTION
# -------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Churn Prefect Pipeline")

    parser.add_argument(
        "--flow",
        choices=["all", "train", "entrainement", "evaluate", "code"],
        default="all",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_pipeline()
    elif args.flow in ["train", "entrainement"]:
        train()
    elif args.flow == "evaluate":
        evaluate()
    elif args.flow == "code":
        code()
