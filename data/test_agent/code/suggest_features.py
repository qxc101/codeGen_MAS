"""Use OpenAI to suggest feature engineering strategies based on data profile."""
import json
from typing import Dict, Any, List
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from openai_call import call_openai


def suggest_features(
    summary: Dict[str, Any],
    current_feature_count: int,
    top_feature_names: List[str] = None,
    task_description: str = "",
) -> str:
    """Ask OpenAI to propose feature engineering ideas for the dataset.

    Parameters
    ----------
    summary : dict
        Data summary statistics.
    current_feature_count : int
        Number of features after preprocessing.
    top_feature_names : list[str] or None
        Names of the top-k most important features (for context).
    task_description : str
        The user's task description.

    Returns
    -------
    str
        LLM-generated feature engineering suggestions.
    """
    top_names_str = ", ".join(top_feature_names[:20]) if top_feature_names else "(not available)"

    prompt = f"""I have a tabular regression dataset for predicting financial transaction values.

Data profile:
{json.dumps(summary, indent=2, default=str)}

Current feature count after preprocessing: {current_feature_count}
Top feature names (sample): {top_names_str}

Task: {task_description}

The features are anonymized financial columns (hashed names). Most are very sparse.

Please suggest:
1. Row-level aggregate features to create (and why each helps).
2. Whether PCA or other dimensionality reduction would help, and recommended n_components.
3. Interaction features or transformations worth trying.
4. Any tricks specific to highly sparse financial datasets (e.g., count encoding, log transforms on features).
5. Whether target encoding or leak-free aggregations would be useful.

Be specific and actionable. Limit to the top 5-8 most impactful ideas."""

    response = call_openai(
        prompt=prompt,
        system_message="You are a Kaggle grandmaster specializing in tabular feature engineering for financial datasets. Give specific, high-impact suggestions.",
        temperature=0.4,
    )
    print("=== LLM Feature Engineering Suggestions ===")
    print(response)
    return response
