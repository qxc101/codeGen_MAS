"""Use OpenAI to recommend a preprocessing strategy based on data characteristics."""
import json
from typing import Dict, Any, List
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from openai_call import call_openai


def recommend_preprocessing_strategy(
    summary: Dict[str, Any],
    sparse_cols_count: int = 0,
    duplicate_cols_count: int = 0,
    constant_cols_count: int = 0,
    task_description: str = "",
) -> str:
    """Ask OpenAI to recommend the best preprocessing pipeline for this dataset.

    Parameters
    ----------
    summary : dict
        Data summary statistics.
    sparse_cols_count : int
        Number of highly sparse columns detected.
    duplicate_cols_count : int
        Number of duplicate columns detected.
    constant_cols_count : int
        Number of constant/quasi-constant columns detected.
    task_description : str
        The user's task description.

    Returns
    -------
    str
        LLM-generated preprocessing strategy.
    """
    prompt = f"""I need a preprocessing strategy for a tabular regression dataset.

Data profile:
{json.dumps(summary, indent=2, default=str)}

Issues found:
- {sparse_cols_count} highly sparse columns (>99% zeros)
- {duplicate_cols_count} duplicate columns
- {constant_cols_count} constant/quasi-constant columns

Task: {task_description}

Please recommend:
1. Which missing-value strategy to use (zero-fill, mean, median) and why.
2. Whether to apply log-transform to the target and why.
3. Whether to scale/normalize features and which method.
4. How aggressively to prune sparse/constant columns (threshold recommendations).
5. Any domain-specific preprocessing tips for financial transaction data.

Output a concise, ordered action plan."""

    response = call_openai(
        prompt=prompt,
        system_message="You are an expert ML engineer specializing in tabular data preprocessing. Give a precise, ordered action plan.",
        temperature=0.2,
    )
    print("=== LLM Preprocessing Recommendations ===")
    print(response)
    return response
