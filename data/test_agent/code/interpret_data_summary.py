"""Use OpenAI to interpret EDA summary statistics and suggest next steps."""
import json
from typing import Dict, Any
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from openai_call import call_openai


def interpret_data_summary(
    summary: Dict[str, Any],
    task_description: str = "",
) -> str:
    """Send data summary statistics to OpenAI for interpretation and recommendations.

    Parameters
    ----------
    summary : dict
        Output of summarize_data() — shape, dtypes, missing_pct, zero_pct, target_stats, etc.
    task_description : str
        The user's task description for additional context.

    Returns
    -------
    str
        LLM-generated interpretation with actionable recommendations.
    """
    prompt = f"""I have a tabular regression dataset. Here are the summary statistics:

{json.dumps(summary, indent=2, default=str)}

Task description: {task_description}

Please provide:
1. Key observations about the data (shape, sparsity, target distribution).
2. Potential data quality issues to address.
3. Recommended preprocessing steps (in priority order).
4. Any red flags or things to watch out for during modeling.

Be concise and actionable."""

    response = call_openai(
        prompt=prompt,
        system_message="You are an expert data scientist. Analyze the dataset summary and give actionable advice for a regression task.",
        temperature=0.3,
    )
    print("=== LLM Data Interpretation ===")
    print(response)
    return response
