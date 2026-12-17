import pandas as pd
from sklearn.datasets import fetch_openml
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score,KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

import optuna

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_registry_uri("sqlite:///mlflow.db")

mlflow_experimeent =  mlflow.set_experiment("french_motors_predictions")

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50,150),
        "max_depth": trial.suggest_categorical("max_depth", [5,10,20,50])
    }

    k = trial.suggest_int("k", 3,6)
    
    random_forest_model = RandomForestRegressor(**params , random_state=42)
    cv = KFold(n_splits=k, shuffle=True, random_state=42)
    pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", random_forest_model)]
    )
    cross_valscore = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring= "neg_mean_absolute_error")
    score_mean = float(cross_valscore.mean())
    
    with mlflow.start_run(run_name=f"trail_{trial.number}", nested=True):
        mlflow.log_params(params)
        mlflow.log_param("k", k)
        
        mlflow.log_metric("neg_mean_absolute_error", score_mean)

    return score_mean


if __name__ == "__main__":
    print("Tahminleme işlemi başladı.")
    
    insurance = fetch_openml(
    data_id=41214,
    as_frame=True,
    parser="auto"
    )
    df = insurance.frame
    
    print("veri okundu.")
    
    randomize = np.random.default_rng(seed = 42)

    start_date = pd.Timestamp("2016-01-01")
    end_date = pd.Timestamp("2026-12-31")

    random_days = randomize.integers(
        low = 0,
        high=(end_date-start_date).days + 1,
        size=len(df)
    )

    df["PolicyDate"] = start_date + pd.to_timedelta(random_days, unit="D")
    
    print("tarihler oluşturuldu.")
    
    df_copy = df.sort_values("PolicyDate", ascending=True)
    df_copy.reset_index(drop=True,inplace=True)
    
    df_train = df_copy[df_copy["PolicyDate"]< "2023-01-01"]
    df_valid = df_copy[(df_copy["PolicyDate"] >= "2023-01-01") & (df_copy["PolicyDate"] < "2025-01-01")]
    df_test = df_copy[df_copy["PolicyDate"]>= "2025-01-01"]
    
    print("veri eğitim, validasyon ve test olarak ayrıldı.")
    
    TARGET = "ClaimNb"
    DROP_COLUMNS = ["IDpol","ClaimNb","PolicyDate","PolicyMonth"]
    
    feature_columns = [c for c in df_copy.columns if c not in DROP_COLUMNS]
    
    X_train = df_train[feature_columns]
    y_train = df_train[TARGET]

    X_valid = df_valid[feature_columns]
    y_valid = df_valid[TARGET]

    X_test = df_test[feature_columns]
    y_test = df_test[TARGET]
    
    print("değişken seçimi yapıldı.")
    
    categorical_columns = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_columns = X_train.select_dtypes(exclude=["object", "category"]).columns.tolist()
    
    preprocessor = ColumnTransformer(
    transformers=[
        ('numeric', StandardScaler(), numeric_columns),
        ('categorical', OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns)
    ]
    )
    
    print("processor oluşturuldu.")
    
    random_forest_model = RandomForestRegressor(random_state=155)
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", random_forest_model)]
    )

    pipeline.fit(X=X_train, y=y_train)
    valid_prediction = pipeline.predict(X_valid)
    
    print("Base model skoru: ", mean_absolute_error(y_true=y_valid, y_pred=valid_prediction))
    
    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    baseline_random_forest = RandomForestRegressor(n_estimators=50, random_state=42)

    baseline_pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", baseline_random_forest)]
    )

    baseline_score = cross_val_score(baseline_pipeline, X_train, y_train, cv=cv, scoring= "neg_mean_absolute_error")
    baseline_score_mean = float(baseline_score.mean())

    print("Baseline cv mae score: ", baseline_score_mean)
    
    with mlflow.start_run(run_name="baseline_model"):
        mlflow.log_param("n_estimator", 50)
        mlflow.log_metric("neg_mean_absolute_error", baseline_score_mean)
        
    print("Mlflow baseline skor işlemi tamamlandı.")
        
    with mlflow.start_run(run_name="hiperparametre_optimizasyonu", nested=True):
        sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=5)

        study = optuna.create_study(direction="maximize", sampler=sampler)

        study.optimize(objective, n_trials=4)
        
        mlflow.log_params(study.best_params)
        
        mlflow.log_metric("neg_mean_absolute_error", study.best_value)
        
    print("Mlflow hiperparametree optimizasyonu tamamlandı.")
    
    with mlflow.start_run(run_name="best_model_register", nested = True):

        best_model = RandomForestRegressor(**study.best_params)
        best_pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", best_model)]
        )
        cv = KFold(n_splits=study.best_params["k"], shuffle=True, random_state=42)
        cross_val_bestscore = cross_val_score(best_pipeline, X_train, y_train, cv=cv, scoring= "neg_mean_absolute_error")
        best_score_mean = float(cross_val_bestscore.mean())

        print("Best cv mae score: ", best_score_mean)
        
        mlflow.log_params(study.best_params)
        
        mlflow.log_metric("neg_mean_absolute_error", best_score_mean)
        
        register_model = mlflow.sklearn.log_model(
            sk_model=best_model,
            name = "french_motor_prediction",
            input_example=X_train.head(3)
        )

    print("Kaydedilen model: ", register_model.model_uri)
    print("Mlflow best model kaydetmee işleemi tamamlandı.")
        


    