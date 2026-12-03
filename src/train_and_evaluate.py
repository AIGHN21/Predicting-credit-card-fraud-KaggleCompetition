import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss


def feature_engineering(df):
    train_df = df.copy()
    cat_cols = train_df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    encoder = LabelEncoder()
    for feature in cat_cols:
        train_df[feature] = encoder.fit_transform(train_df[feature])
    train_df["velocity_count_last_24h"] = train_df["velocity_score"] * train_df["txn_count_last_24h"]
    train_df["mean_velocity_score"] = train_df.groupby("txn_count_last_24h")["velocity_score"].transform("mean")
    train_df["ip_foreign"] = train_df["ip_country_mismatch"] ^ train_df["is_foreign_transaction"]
    return train_df


def feature_selection(df):
    features_selection = [
        "velocity_count_last_24h",
        "customer_age",
        "cvv_retry_count",
        "velocity_score",
        "merchant_risk_score",
        "is_foreign_transaction",
        "is_new_merchant",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
    ]
    X = df[features_selection]
    y = df["is_fraud"]
    return X, y


def build_models():
    xgb_model = XGBClassifier(
        n_estimators=500,
        learning_rate=0.1,
        max_depth=5,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42,
    )

    lgb_model = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=-1,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        reg_lambda=1.0,
        objective="binary",
        metric="binary_logloss",
        n_jobs=-1,
        random_state=42,
        verbosity=-1,
    )

    return {
        "xgboost": {"model": xgb_model, "use_category": False},
        "lightgbm": {"model": lgb_model, "use_category": True},
    }


def prepare_X(X, use_category, categorical_features):
    """LightGBM cần cột categorical ở dạng 'category'; XGBoost giữ nguyên."""
    X = X.copy()  # tránh sửa trực tiếp X gốc (model sau sẽ bị ảnh hưởng)
    if use_category:
        for col in categorical_features:
            X[col] = X[col].astype("category")
    return X


def run_pipeline_for_model(name, model, X, y, kfold, scoring):
    # --- Cross-validation ---
    scores = cross_validate(
        model, X, y,
        cv=kfold,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1,
    )

    print(f"\n===== {name.upper()} CROSS VALIDATION =====")
    cv_metrics = {}
    for metric in ["accuracy", "f1_macro", "roc_auc"]:
        train_mean = np.mean(scores[f"train_{metric}"])
        val_mean = np.mean(scores[f"test_{metric}"])
        cv_metrics[metric] = {"train": float(train_mean), "validation": float(val_mean)}
        print(f"{metric.upper()} -> Train: {train_mean:.4f} | Validation: {val_mean:.4f}")

    # Log loss: sklearn dùng negative log loss
    train_logloss = -np.mean(scores["train_neg_log_loss"])
    val_logloss = -np.mean(scores["test_neg_log_loss"])
    cv_metrics["log_loss"] = {"train": float(train_logloss), "validation": float(val_logloss)}
    print(f"LOG LOSS -> Train: {train_logloss:.4f} | Validation: {val_logloss:.4f}")

    # --- Kết quả từng fold (train & validation) để xuất CSV ---
    fold_df = pd.DataFrame({
        "model": name,
        "fold": np.arange(1, len(scores["test_accuracy"]) + 1),
    })
    for metric in ["accuracy", "f1_macro", "roc_auc"]:
        fold_df[f"train_{metric}"] = scores[f"train_{metric}"]
        fold_df[f"val_{metric}"] = scores[f"test_{metric}"]
    fold_df["train_log_loss"] = -scores["train_neg_log_loss"]
    fold_df["val_log_loss"] = -scores["test_neg_log_loss"]

    # --- OOF prediction ---
    oof_proba = cross_val_predict(
        model, X, y,
        cv=kfold,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    oof_pred = (oof_proba >= 0.5).astype(int)

    oof_metrics = {
        "accuracy": float(accuracy_score(y, oof_pred)),
        "f1": float(f1_score(y, oof_pred)),
        "roc_auc": float(roc_auc_score(y, oof_proba)),
        "log_loss": float(log_loss(y, oof_proba)),
    }
    print(f"\n===== {name.upper()} OOF PREDICTION =====")
    print("Accuracy:", oof_metrics["accuracy"])
    print("F1:", oof_metrics["f1"])
    print("ROC-AUC:", oof_metrics["roc_auc"])
    print("Log Loss:", oof_metrics["log_loss"])

    model.fit(X, y)

    return {"cv": cv_metrics, "oof": oof_metrics}, fold_df


def main():
    preprocessed_df = feature_engineering(pd.read_csv("./data/processed/train_processed.csv"))
    X, y = feature_selection(preprocessed_df)
    MODEL_DIR = Path("./model")
    categorical_features = [
        "is_foreign_transaction",
        "is_new_merchant",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
    ]
    SCORING = ["accuracy", "f1_macro", "roc_auc", "neg_log_loss"]

    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = build_models()
    all_metrics = {}
    fold_results = []

    for name, cfg in models.items():
        X_model = prepare_X(X, cfg["use_category"], categorical_features)
        all_metrics[name], fold_df = run_pipeline_for_model(
            name, cfg["model"], X_model, y, kfold, SCORING
        )
        fold_results.append(fold_df)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    fold_results_df = pd.concat(fold_results, ignore_index=True)
    fold_results_df.to_csv(MODEL_DIR / "cv_results_per_fold.csv", index=False)

    summary_df = fold_results_df.drop(columns="fold").groupby("model").agg(["mean", "std"])
    summary_df.columns = [f"{col}_{stat}" for col, stat in summary_df.columns]
    summary_df.reset_index().to_csv(MODEL_DIR / "cv_results_summary.csv", index=False)
    print(f"Đã lưu: {MODEL_DIR / 'cv_results_per_fold.csv'}")
    print(f"Đã lưu: {MODEL_DIR / 'cv_results_summary.csv'}")

    for name, cfg in models.items():
        path = MODEL_DIR / f"{name}_model.joblib"
        joblib.dump(cfg["model"], path)
        print(f"Đã lưu: {path}")

    # Thông tin cần khi dự đoán: danh sách feature, cột categorical, metric
    metadata = {
        "features": X.columns.tolist(),
        "categorical_features": categorical_features,
        "metrics": all_metrics,
    }
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Đã lưu: {MODEL_DIR / 'metadata.json'}")


if __name__ == "__main__":
    main()