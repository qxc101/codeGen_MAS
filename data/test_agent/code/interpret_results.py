"""Use OpenAI to interpret modeling results and generate a final report."""
import json
from typing import Dict, Any, List
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from openai_call import call_openai


def interpret_results(
    baseline_rmsle: float,
    gbm_rmsle: float,
    baseline_name: str = "Ridge",
    gbm_name: str = "LightGBM",
    n_features: int = 0,
    n_train: int = 0,
    n_test: int = 0,
    fold_scores: List[float] = None,
    task_description: str = "",
) -> str:
    """Ask OpenAI to interpret the modeling results and write a summary report.

    Parameters
    ----------
    baseline_rmsle : float
        CV RMSLE from the baseline model.
    gbm_rmsle : float
        CV RMSLE from the gradient boosting model.
    baseline_name : str
    gbm_name : str
    n_features : int
        Number of features used.
    n_train : int
        Number of training samples.
    n_test : int
        Number of test samples.
    fold_scores : list[float] or None
        Per-fold RMSLE scores from the best model.
    task_description : str

    Returns
    -------
    str
        LLM-generated analysis report.
    """
    fold_str = json.dumps(fold_scores, default=str) if fold_scores else "(not provided)"

    prompt = f"""Here are the results of a tabular regression modeling pipeline:

Task: {task_description}
Training samples: {n_train}
Test samples: {n_test}
Features used: {n_features}

Model results (5-fold CV RMSLE):
- {baseline_name} (baseline): {baseline_rmsle:.6f}
- {gbm_name} (strong model): {gbm_rmsle:.6f}

{gbm_name} per-fold RMSLE: {fold_str}

Please provide:
1. Interpretation of the results — how good are these scores and what do they mean.
2. Which model performed better and by how much (percentage improvement).
3. Whether the fold variance suggests overfitting or instability.
4. Top 3 concrete next steps to improve the score further.
5. A brief final recommendation on which model to use for submission.

Write a professional but concise analysis report."""

    response = call_openai(
        prompt=prompt,
        system_message="You are a senior data scientist writing an analysis report for stakeholders. Be precise and insightful.",
        temperature=0.3,
    )
    print("=== LLM Results Interpretation ===")
    print(response)
    return response
