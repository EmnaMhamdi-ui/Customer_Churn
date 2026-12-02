"""Pipeline Prefect - Customer Churn (MLOps).
Usage : python pipeline_prefect.py --flow train
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from prefect import flow, task, get_run_logger

from model_pipeline import (
    prepare_data as mp_prepare_data,
    train_model as mp_train_model,
    evaluate_model as mp_evaluate_model,
    save_model as mp_save_model,
    load_model as mp_load_model,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = str(BASE_DIR / "Churn_Modelling.csv")
MODEL_FILE = str(BASE_DIR / "classifier.joblib")
PYTHON_BIN = sys.executable
PY_FILES = [
    "main.py",
    "model_pipeline.py",
    "pipeline_prefect.py",
    "deploy.py",
    "app.py",
]


def _run(cmd, check=True):
    """Execute une commande dans le dossier du projet et logue la sortie."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(
        cmd, cwd=BASE_DIR, capture_output=True, text=True, check=False
    )
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)
    if check and result.returncode != 0:
        raise RuntimeError(f"Echec ({result.returncode}) : {' '.join(cmd)}")
    return result.returncode


# ----------------------------- TASKS ---------------------------------------
@task(name="Install dependencies", retries=1, retry_delay_seconds=5)
def install_dependencies():
    _run([PYTHON_BIN, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Prepare data")
def prepare_data():
    return mp_prepare_data(DATA_FILE)


@task(name="Train model")
def train_model(x_train, y_train):
    return mp_train_model(x_train, y_train)


@task(name="Save model")
def save_model(model):
    mp_save_model(model, MODEL_FILE)


@task(name="Load model")
def load_model():
    return mp_load_model(MODEL_FILE)


@task(name="Evaluate model")
def evaluate_model(model, x_test, y_test):
    accuracy, matrix = mp_evaluate_model(model, x_test, y_test)
    get_run_logger().info("Accuracy = %.2f %%", accuracy * 100)
    get_run_logger().info("Matrice de confusion : %s", matrix.tolist())
    return accuracy


@task(name="Predict sample")
def predict_sample(model, x_test, y_test, n=5):
    preds = model.predict(x_test.head(n))
    logger = get_run_logger()
    for pred, real in zip(preds, y_test.head(n)):
        logger.info("Prediction=%s | Reel=%s", pred, real)
    return preds.tolist()


@task(name="Run tests")
def run_tests():
    _run([PYTHON_BIN, "-m", "pytest", "-v"])


@task(name="Black")
def run_black():
    _run([PYTHON_BIN, "-m", "black", *PY_FILES], check=False)


@task(name="Pylint")
def run_pylint():
    _run([PYTHON_BIN, "-m", "pylint", *PY_FILES, "--exit-zero"], check=False)


@task(name="Bandit")
def run_bandit():
    _run([PYTHON_BIN, "-m", "bandit", "-q", *PY_FILES], check=False)


@task(name="Clean files")
def clean_files():
    logger = get_run_logger()
    for name in ["__pycache__", ".pytest_cache"]:
        path = BASE_DIR / name
        if path.exists():
            shutil.rmtree(path)
            logger.info("Supprime : %s", name)
    model = Path(MODEL_FILE)
    if model.exists():
        model.unlink()
        logger.info("Supprime : %s", model.name)


@task(name="Start API")
def start_api():
    logger = get_run_logger()
    logger.info("Lancement de FastAPI sur http://127.0.0.1:8000/docs")
    subprocess.run(
        [PYTHON_BIN, "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=BASE_DIR,
        check=True,
    )


# ----------------------------- FLOWS ---------------------------------------
@flow(name="install", log_prints=True)
def flow_install():
    install_dependencies()


@flow(name="prepare", log_prints=True)
def flow_prepare():
    x_train, x_test, _, _ = prepare_data()
    print(f"Train: {x_train.shape} | Test: {x_test.shape}")


@flow(name="train", log_prints=True)
def flow_train():
    x_train, _, y_train, _ = prepare_data()
    model = train_model(x_train, y_train)
    save_model(model)


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    _, x_test, _, y_test = prepare_data()
    model = load_model()
    evaluate_model(model, x_test, y_test)


@flow(name="predict", log_prints=True)
def flow_predict():
    _, x_test, _, y_test = prepare_data()
    model = load_model()
    predict_sample(model, x_test, y_test)


@flow(name="test", log_prints=True)
def flow_test():
    run_tests()


@flow(name="clean", log_prints=True)
def flow_clean():
    clean_files()


@flow(name="api", log_prints=True)
def flow_api():
    start_api()


@flow(name="code", log_prints=True)
def flow_code():
    run_black()
    run_pylint()
    run_bandit()


@flow(name="model", log_prints=True)
def flow_model():
    x_train, x_test, y_train, y_test = prepare_data()
    model = train_model(x_train, y_train)
    save_model(model)
    evaluate_model(model, x_test, y_test)


@flow(name="all", log_prints=True)
def flow_all():
    flow_install()
    flow_code()
    flow_test()
    flow_train()
    flow_evaluate()
    flow_predict()


FLOWS = {
    "install": flow_install,
    "prepare": flow_prepare,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "test": flow_test,
    "clean": flow_clean,
    "api": flow_api,
    "all": flow_all,
    "code": flow_code,
    "model": flow_model,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
