import torch
import mlflow
import mlflow.sklearn

from pathlib import Path
from joblib import load
from importlib.metadata import version

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_registry_uri("sqlite:///mlflow.db")

mlflow.set_experiment("wine_app_test")

file_path = Path(__file__).with_name("wine_test.joblib")
model = load(file_path)

with mlflow.start_run(run_name="model_register"):

    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name="wine_test",
        registered_model_name="wine_test",
        serialization_format="skops",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
        pip_requirements=[
            f"scikit-learn=={version('scikit-learn')}",
            f"numpy=={version('numpy')}",
            f"pandas=={version('pandas')}",
            f"scipy=={version('scipy')}",
            f"joblib=={version('joblib')}",
            f"skops=={version('skops')}"
        ]
    )

print("Model başarıyla register edildi.")
print(f"Model URI: {model_info.model_uri}")