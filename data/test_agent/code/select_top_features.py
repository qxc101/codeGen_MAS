"""Select top-k features by importance using a quick LightGBM or mutual-info pass."""
import pandas as pd
import numpy as np
from typing import List, Tuple


def select_top_features(
    train_df: pd.DataFrame,
    target_col: str = "target",
    exclude_cols: List[str] = None,
    top_k: int = 500,
) -> List[str]:
    """Select the top-k features by variance (fast heuristic).

    Falls back to variance-based ranking if lightgbm is unavailable.

    Parameters
    ----------
    train_df : pd.DataFrame
    target_col : str
    exclude_cols : list[str] or None
    top_k : int
        Number of features to keep.

    Returns
    -------
    list[str]
        Selected feature names.
    """
    if exclude_cols is None:
        exclude_cols = ["ID", "target"]
    feat_cols = [c for c in train_df.columns if c not in exclude_cols]

    try:
        import lightgbm as lgb
        X = train_df[feat_cols].values
        y = train_df[target_col].values
        model = lgb.LGBMRegressor(n_estimators=100, max_depth=5, n_jobs=-1,
                                   verbose=-1, random_state=42)
        model.fit(X, y)
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_k]
        selected = [feat_cols[i] for i in indices]
    except ImportError:
        variances = train_df[feat_cols].var()
        selected = variances.nlargest(top_k).index.tolist()

    print(f"Selected top {len(selected)} features out of {len(feat_cols)}")
    return selected
