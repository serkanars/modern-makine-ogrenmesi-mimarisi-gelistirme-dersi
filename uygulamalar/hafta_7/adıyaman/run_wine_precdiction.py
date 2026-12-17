from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures
import numpy as np

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
import optuna
import json
import joblib

##########################################

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_registry_uri("sqlite:///mlflow.db")
mlflow.set_experiment("wine_prediction")

def candidate(k, n_estimator, max_depth):
    return Pipeline(
        [
            ("features", engineering),
            ("selection", SelectKBest(score_func=f_classif, k=k)),
            ("model", RandomForestClassifier(n_estimators=n_estimator, max_depth= max_depth, random_state=42))
        ]
    )
    
def cv_f1(estimator):
    score = cross_val_score(estimator, X_train, y_train, cv=cv, scoring="f1_macro", error_score="raise")
    return float(score.mean()), float(score.std())

def load_model():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_registry_uri("sqlite:///mlflow.db")
    
    uri = json.loads(("model_config.json").read_text(encoding = "utf-8"))["model_uri"]
    return mlflow.sklearn.load_model(uri), uri

if __name__ == "__main__":
    print("Wine tahmin işlemi başlıyor...")
    
    datasets = load_wine(as_frame=True)
    data = datasets["frame"]
    
    print("veriler yüklendi.")

    X = data.drop(columns=["target"]).copy()
    y = data["target"].copy()
    X_train, X_test, y_train, y_test= train_test_split(X,y, test_size=0.25, stratify=y, random_state=42)
    
    print("Veriler train ve test olarak ayrıldı.")

    FEATURES = ['alcohol', 'ash', 'alcalinity_of_ash', 'magnesium',
        'total_phenols', 'flavanoids', 'nonflavanoid_phenols',
        'proanthocyanins', 'hue']

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    engineering = ColumnTransformer(
        [
            ("etkilesim", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False), ["alcohol", "color_intensity"]),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"),["proanthocyanins"])
        ], remainder="passthrough"
    )

    print("Engineering işlemleri tamamlandı.")
    
    print("Mflow run işlemi başladı.")
    baseline = RandomForestClassifier(n_estimators=100, random_state=42)

    with mlflow.start_run(run_name = "wine_model_selection") as run:
        mlflow.log_params({"dataset": "UCI Wine"
                        , "seed": 42, "fold":3, "train" : 8})
        
        with mlflow.start_run(run_name="baseline", nested=True):
            base_mean, base_std = cv_f1(baseline)
            
            mlflow.log_metrics({"cv_macro_f1": base_mean, "cv_macro_f1_std": base_std})
            
            
            def objective(trial):
                settings = {
                    "k": trial.suggest_categorical("k", [3,4,5,6]),
                    "n_estimator": trial.suggest_categorical("n_estimator", [60,100,150]),
                    "max_depth": trial.suggest_categorical("max_depth", [3,6,None])
                }
                
                with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                    mean, std = cv_f1(candidate(**settings))
                    mlflow.log_params({key: str(val) for key, val in settings.items()})
                    mlflow.log_metrics({"cv_macro_f1": mean, "cv_macro_f1_std":std})
                    
                return mean

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed = 42, n_startup_trials=4)
        )
        
        study.optimize(objective, n_trials=8)
        
        model = candidate(**study.best_params)
        model.fit(X_train, y_train)
        joblib.dump(model, "wine_randomforest.joblib")
        
        #names = model["features"].get_feature_name_out()
        #selected = names[model["selection"].get_support()].tolist()
        score = f1_score(y_test, model.predict(X_test), average="macro")
        example = X_train.head(3)
        
        client = MlflowClient()
        
        with mlflow.start_run(run_name="final", nested=True):
            mlflow.log_params({"selected_model": "tuned_pipeline_demo",
                            **{f"best_trial_{k}": str(v) for k, v in study.best_params.items()}})
            mlflow.log_metrics({"cv_macro_f1": study.best_value, "test_macro_f1": score})
            #mlflow.log_dict({"api_inputs": FEATURES, "best_trial_features": selected}, "features.json")


            src_name = "wine_randomforest.joblib"
            client.create_registered_model(src_name)
            src_uri = f"runs:/{run.info.run_id}/sklearn-model"
            mv_src = client.create_model_version(src_name, src_uri, run.info.run_id)
    
    print("Prediction işleemi tamamlandı, model mlflow'da versiyonlandı.")