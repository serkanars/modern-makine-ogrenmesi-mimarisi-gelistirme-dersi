import torch
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_registry_uri("sqlite:///mlflow.db")

model = mlflow.sklearn.load_model("models:/wine_test/1")

print("Model başarıyla yüklendi.")
print(type(model))