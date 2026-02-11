import os
import sys
import numpy as np
import pandas as pd

# Ensure code directory is importable
sys.path.insert(0, "/home/qxc19/projects/MAS/data/test_agent/code")

# Import agent methods
from load_train_data import load_train_data
from load_test_data import load_test_data
from summarize_data import summarize_data
from detect_sparsity import detect_sparsity
from interpret_data_summary import interpret_data_summary
from remove_constant_columns import remove_constant_columns
from remove_duplicate_columns import remove_duplicate_columns
from handle_missing_values import handle_missing_values
from log_transform_target import log_transform_target
from recommend_preprocessing_strategy import recommend_preprocessing_strategy
from create_aggregate_features import create_aggregate_features
from select_top_features import select_top_features
from suggest_features import suggest_features
from train_ridge_baseline import train_ridge_baseline
from cross_validate import cross_validate
from train_lightgbm import train_lightgbm
from compute_rmsle import compute_rmsle
from predict_test import predict_test
from save_submission import save_submission
from interpret_results import interpret_results

# Import constraint check functions
from check_no_missing import check_no_missing
from check_rmsle_threshold import check_rmsle_threshold
from check_predictions_shape import check_predictions_shape
from check_no_negative_predictions import check_no_negative_predictions
from check_submission_csv import check_submission_csv


def main():
    # File paths
    train_path = "/home/qxc19/projects/MAS/data/train.csv"
    test_path = "/home/qxc19/projects/MAS/data/test.csv"
    submission_path = "/home/qxc19/projects/MAS/data/test_agent/submission.csv"
    task_description = "Predict the value of transactions for each potential customer. The target column is 'target'."

    print("=== Step 1: Load Data ===")
    train_df = load_train_data(train_path)
    # Constraint: train_not_empty (len(df) > 0)
    try:
        train_not_empty = len(train_df) > 0
        print(f"Train not empty check: {'PASS' if train_not_empty else 'FAIL'} (rows={len(train_df)})")
    except Exception as e:
        print(f"Train not empty check: EXCEPTION => {e}")

    test_df = load_test_data(test_path)
    # Constraint: test_not_empty (len(df) > 0)
    try:
        test_not_empty = len(test_df) > 0
        print(f"Test not empty check: {'PASS' if test_not_empty else 'FAIL'} (rows={len(test_df)})")
    except Exception as e:
        print(f"Test not empty check: EXCEPTION => {e}")

    print("\n=== Step 2: Exploratory Data Analysis ===")
    summary = summarize_data(train_df)
    sparse_cols, sparsity_stats = detect_sparsity(train_df, threshold=0.99)
    try:
        _ = interpret_data_summary(summary=summary, task_description=task_description)
    except Exception as e:
        print(f"Warning: interpret_data_summary failed: {e}")

    print("\n=== Step 3: Preprocessing ===")
    # Remove constant/quasi-constant columns
    train_df_const, test_df_const, dropped_constant = remove_constant_columns(
        train_df=train_df, test_df=test_df, threshold=0.01, exclude_cols=["ID", "target"]
    )
    # Remove duplicate columns
    train_df_nodup, test_df_nodup, dropped_duplicate = remove_duplicate_columns(
        train_df=train_df_const, test_df=test_df_const, exclude_cols=["ID", "target"]
    )
    # Handle missing values
    train_df_filled, test_df_filled = handle_missing_values(
        train_df=train_df_nodup, test_df=test_df_nodup, strategy="zero"
    )
    # Constraint: no_missing_after for train
    try:
        passed_train_missing = check_no_missing(train_df_filled)
        print(f"Check no missing (train): {'PASS' if passed_train_missing else 'FAIL'}")
    except Exception as e:
        print(f"Check no missing (train): EXCEPTION => {e}")
    # Constraint: no_missing_after for test
    try:
        passed_test_missing = check_no_missing(test_df_filled)
        print(f"Check no missing (test): {'PASS' if passed_test_missing else 'FAIL'}")
    except Exception as e:
        print(f"Check no missing (test): EXCEPTION => {e}")

    # LLM recommendation for preprocessing strategy
    try:
        _ = recommend_preprocessing_strategy(
            summary=summary,
            sparse_cols_count=len(sparse_cols),
            duplicate_cols_count=len(dropped_duplicate),
            constant_cols_count=len(dropped_constant),
            task_description=task_description,
        )
    except Exception as e:
        print(f"Warning: recommend_preprocessing_strategy failed: {e}")

    print("\n=== Step 4: Target Log-Transform ===")
    train_df_log = log_transform_target(train_df_filled, target_col="target")

    print("\n=== Step 5: Feature Engineering ===")
    # Aggregate features
    train_fe, test_fe = create_aggregate_features(train_df=train_df_log, test_df=test_df_filled, exclude_cols=["ID", "target"])
    # Feature selection (top-k)
    selected_features = select_top_features(train_df=train_fe, target_col="target", exclude_cols=["ID", "target"], top_k=500)
    feature_cols = selected_features
    print(f"Using {len(feature_cols)} features for modeling.")

    # LLM feature suggestions
    try:
        _ = suggest_features(
            summary=summary,
            current_feature_count=len(feature_cols),
            top_feature_names=feature_cols,
            task_description=task_description,
        )
    except Exception as e:
        print(f"Warning: suggest_features failed: {e}")

    print("\n=== Step 6: Baseline Model — Ridge Regression ===")
    ridge_alpha = 1.0
    ridge_model, ridge_oof, ridge_cv_rmsle = train_ridge_baseline(
        train_df=train_fe,
        feature_cols=feature_cols,
        target_col="target",
        alpha=ridge_alpha,
        n_splits=5,
    )
    # Constraint: rmsle_reasonable (<2.0)
    try:
        ok_ridge = check_rmsle_threshold(float(ridge_cv_rmsle), threshold=2.0)
        print(f"Ridge RMSLE threshold check: {'PASS' if ok_ridge else 'FAIL'}")
    except Exception as e:
        print(f"Ridge RMSLE threshold check: EXCEPTION => {e}")

    print("\n=== Step 7: Cross-Validate (Generic Driver) ===")
    # Use Ridge as model factory for cross_validate
    def ridge_factory():
        from sklearn.linear_model import Ridge
        return Ridge(alpha=ridge_alpha)

    cv_oof, cv_fold_scores, cv_mean_rmsle = cross_validate(
        train_df=train_fe,
        feature_cols=feature_cols,
        target_col="target",
        model_factory=ridge_factory,
        n_splits=5,
    )

    print("\n=== Step 8: Strong Model — LightGBM ===")
    gbm_models = None
    gbm_oof = None
    gbm_cv_rmsle = None
    try:
        gbm_models, gbm_oof, gbm_cv_rmsle = train_lightgbm(
            train_df=train_fe,
            feature_cols=feature_cols,
            target_col="target",
            n_splits=5,
            params=None,
        )
        # Constraint: rmsle_reasonable (<2.0)
        try:
            ok_gbm = check_rmsle_threshold(float(gbm_cv_rmsle), threshold=2.0)
            print(f"LightGBM RMSLE threshold check: {'PASS' if ok_gbm else 'FAIL'}")
        except Exception as e:
            print(f"LightGBM RMSLE threshold check: EXCEPTION => {e}")
    except Exception as e:
        print(f"Warning: train_lightgbm failed: {e}")

    print("\n=== Step 9: Evaluate RMSLE (Original Scale) ===")
    # Convert OOF predictions from log-space to original and compute RMSLE using compute_rmsle
    y_true_log = train_fe["target"].values
    y_true = np.expm1(y_true_log)

    # Baseline OOF RMSLE on original scale
    ridge_pred_orig = np.expm1(ridge_oof)
    ridge_eval_rmsle = compute_rmsle(y_true=y_true, y_pred=ridge_pred_orig)
    # Constraint for compute_rmsle: non-negative (inline check)
    try:
        non_neg_check = ridge_eval_rmsle >= 0.0
        print(f"RMSLE non-negative check (Ridge OOF): {'PASS' if non_neg_check else 'FAIL'}")
    except Exception as e:
        print(f"RMSLE non-negative check (Ridge OOF): EXCEPTION => {e}")

    # GBM OOF RMSLE on original scale (if available)
    gbm_eval_rmsle = None
    if gbm_oof is not None:
        gbm_pred_orig = np.expm1(gbm_oof)
        gbm_eval_rmsle = compute_rmsle(y_true=y_true, y_pred=gbm_pred_orig)
        try:
            non_neg_check_gbm = gbm_eval_rmsle >= 0.0
            print(f"RMSLE non-negative check (GBM OOF): {'PASS' if non_neg_check_gbm else 'FAIL'}")
        except Exception as e:
            print(f"RMSLE non-negative check (GBM OOF): EXCEPTION => {e}")

    print("\n=== Step 10: Predict on Test and Save Submission ===")
    # Choose models for test prediction
    models_for_prediction = None
    if gbm_models is not None and isinstance(gbm_models, list) and len(gbm_models) > 0:
        models_for_prediction = gbm_models
        print("Using LightGBM models for test predictions.")
    else:
        models_for_prediction = [ridge_model]
        print("Using Ridge model for test predictions.")

    # Generate predictions
    preds_test = predict_test(
        models=models_for_prediction,
        test_df=test_fe,
        feature_cols=feature_cols,
        inverse_log=True,
    )
    # Constraints: predictions_match_test and no_negatives
    try:
        shape_ok = check_predictions_shape(predictions=preds_test, test_df=test_fe)
        print(f"Predictions length check: {'PASS' if shape_ok else 'FAIL'}")
    except Exception as e:
        print(f"Predictions length check: EXCEPTION => {e}")
    try:
        nonneg_ok = check_no_negative_predictions(predictions=preds_test)
        print(f"No-negative predictions check: {'PASS' if nonneg_ok else 'FAIL'}")
    except Exception as e:
        print(f"No-negative predictions check: EXCEPTION => {e}")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(submission_path), exist_ok=True)
    saved_path = save_submission(
        test_df=test_fe,
        predictions=preds_test,
        output_path=submission_path,
        id_col="ID",
        target_col="target",
    )
    # Constraint: valid_submission
    try:
        valid_sub = check_submission_csv(
            csv_path=saved_path,
            expected_rows=len(test_fe),
            id_col="ID",
            target_col="target",
        )
        print(f"Submission CSV structure check: {'PASS' if valid_sub else 'FAIL'}")
    except Exception as e:
        print(f"Submission CSV structure check: EXCEPTION => {e}")

    print("\n=== Step 11: Interpret Results (LLM) ===")
    try:
        _ = interpret_results(
            baseline_rmsle=float(ridge_cv_rmsle),
            gbm_rmsle=float(gbm_cv_rmsle) if gbm_cv_rmsle is not None else float(ridge_cv_rmsle),
            baseline_name="Ridge",
            gbm_name="LightGBM",
            n_features=len(feature_cols),
            n_train=len(train_fe),
            n_test=len(test_fe),
            fold_scores=None,
            task_description=task_description,
        )
    except Exception as e:
        print(f"Warning: interpret_results failed: {e}")

    print("\n=== Summary ===")
    print(f"Train rows: {len(train_df)}  |  Test rows: {len(test_df)}")
    print(f"Features used: {len(feature_cols)}")
    print(f"Ridge CV RMSLE (log-space): {ridge_cv_rmsle:.6f}")
    print(f"Ridge OOF RMSLE (original scale): {ridge_eval_rmsle:.6f}")
    if gbm_cv_rmsle is not None and gbm_eval_rmsle is not None:
        print(f"LightGBM CV RMSLE (log-space): {gbm_cv_rmsle:.6f}")
        print(f"LightGBM OOF RMSLE (original scale): {gbm_eval_rmsle:.6f}")
    else:
        print("LightGBM training not available or failed; used Ridge for submission.")
    print(f"Submission saved to: {saved_path}")


if __name__ == "__main__":
    main()
