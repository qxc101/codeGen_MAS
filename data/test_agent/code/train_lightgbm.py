"""Train a LightGBM gradient-boosting regressor with K-Fold CV."""
import pandas as pd
import numpy as np
from typing import List, Tuple


def train_lightgbm(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "target",
    n_splits: int = 5,
    random_state: int = 42,
    params: dict = None,
) -> Tuple[list, np.ndarray, float]:
    """Train LightGBM with K-Fold CV and return models + OOF predictions.

    Parameters
    ----------
    train_df : pd.DataFrame
    feature_cols : list[str]
    target_col : str
    n_splits : int
    random_state : int
    params : dict or None
        LightGBM parameters.  Defaults provided if None.

    Returns
    -------
    tuple
        (list_of_models, oof_predictions, mean_rmsle)
    """
    import lightgbm as lgb
    from sklearn.model_selection import KFold

    if params is None:
        params = {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.01,
            "num_leaves": 31,
            "max_depth": -1,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "n_estimators": 2000,
            "random_state": random_state,
            "verbose": -1,
            "n_jobs": -1,
        }

    X = train_df[feature_cols].values
    y = train_df[target_col].values

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_preds = np.zeros(len(y))
    models = []
    scores = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False),
                       lgb.log_evaluation(period=0)],
        )
        preds = model.predict(X_val)
        oof_preds[val_idx] = preds
        models.append(model)

        fold_rmsle = np.sqrt(np.mean((preds - y_val) ** 2))
        scores.append(fold_rmsle)
        print(f"  Fold {fold+1}: RMSLE = {fold_rmsle:.6f}  "
              f"(best_iter={model.best_iteration_})")

    mean_rmsle = float(np.mean(scores))
    print(f"LightGBM — Mean CV RMSLE: {mean_rmsle:.6f}")
    return models, oof_preds, mean_rmsle
