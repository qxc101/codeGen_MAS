#!/usr/bin/env python3
"""OOPMAS Step 2 (MAF): generate OOP-style agent class specs with Microsoft Agent Framework.

This uses Microsoft Agent Framework (agent-framework) to run a multi-turn conversation
thread so that YAML repair can happen in-context.

Inputs:
- runs/<run_id>/request.json
- agent_temp.yaml

Outputs:
- runs/<run_id>/agent_specs.yaml
- runs/<run_id>/agent_specs_raw.yaml
- runs/<run_id>/agent_specs/<class_name>.yaml

Auth:
- Requires OPENAI_API_KEY

Model:
- Defaults to gpt-5.2

Install:
- pip install agent-framework --pre

Note:
- The agent is instructed to output YAML only.
- We additionally encourage YAML block scalars (|) for any code-like fields to reduce parse errors.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None


@dataclass
class RunRequest:
    run_id: str
    created_utc: str
    task_description: str
    domain: str
    files: List[Dict[str, Any]]
    constraints: Dict[str, Any]


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_request(run_dir: Path) -> RunRequest:
    data = _read_json(run_dir / "request.json")
    return RunRequest(
        run_id=data["run_id"],
        created_utc=data.get("created_utc", ""),
        task_description=data.get("task_description", ""),
        domain=data.get("domain", "general"),
        files=data.get("files", []) or [],
        constraints=data.get("constraints", {}) or {},
    )


def load_template(template_path: Path) -> str:
    txt = Path(template_path).read_text(encoding="utf-8")
    if not txt.strip():
        raise ValueError(f"Empty template: {template_path}")
    return txt


def safe_filename(name: str) -> str:
    name = name.strip()
    name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)
    return name or "agent"


def strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", s)
        s = re.sub(r"\n```\s*$", "", s)
    return s.strip() + "\n"


def validate_and_normalize_agents(doc: Any) -> List[Dict[str, Any]]:
    if not isinstance(doc, list):
        raise ValueError("Top-level YAML must be a list")

    out: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for i, item in enumerate(doc):
        if not isinstance(item, dict) or "agent" not in item or len(item) != 1:
            raise ValueError(f"Item {i} must be a dict with a single key 'agent'")
        agent = item["agent"]
        if not isinstance(agent, dict):
            raise ValueError(f"Item {i}.agent must be a dict")

        class_name = str(agent.get("class_name", "")).strip()
        if not class_name:
            raise ValueError(f"Item {i}.agent.class_name must be non-empty")
        if class_name in seen:
            raise ValueError(f"Duplicate agent.class_name: {class_name}")
        seen.add(class_name)

        agent.setdefault("doc", "")
        agent.setdefault("attributes", [])
        agent.setdefault("methods", [])
        agent.setdefault("helpers", [])

        for m in agent.get("methods", []) if isinstance(agent.get("methods"), list) else []:
            if isinstance(m, dict):
                m.setdefault("inputs", [])
                m.setdefault("outputs", {"value": "", "doc": ""})
                m.setdefault("logic", {"code": ""})
                m.setdefault("test", {"constraints": []})

        out.append({"agent": agent})

    return out


def _extract_yaml_error_context(raw: str, err: Exception, context_lines: int = 6) -> str:
    if not hasattr(err, "problem_mark") or getattr(err, "problem_mark") is None:
        return ""
    mark = getattr(err, "problem_mark")
    line0 = getattr(mark, "line", None)
    col0 = getattr(mark, "column", None)
    if line0 is None:
        return ""

    lines = raw.splitlines()
    lo = max(0, int(line0) - context_lines)
    hi = min(len(lines), int(line0) + context_lines + 1)

    out: List[str] = []
    for idx in range(lo, hi):
        prefix = ">" if idx == int(line0) else " "
        out.append(f"{prefix} {idx+1:04d}: {lines[idx]}")
        if idx == int(line0) and col0 is not None:
            caret_pad = " " * (len(f"{prefix} {idx+1:04d}: ") + int(col0))
            out.append(f"{caret_pad}^")
    return "\n".join(out)


def build_generation_prompt(req: RunRequest, template_yaml: str, max_agents: int) -> str:
    files_summary = "\n".join([f"- {f.get('kind')}: {f.get('path')}" for f in req.files]) or "(none)"
    constraints_str = json.dumps(req.constraints, indent=2, ensure_ascii=False)

    profile = infer_profile(req)
    profile_instructions = build_profile_instructions(profile, req)

    return textwrap.dedent(
        f"""
        Task:
        Decompose the user task into what information and capabilities are needed.
        Output multiple OOP-style agent class specs in YAML using the provided template schema.
        Each agent should have a clear responsibility that combined together can solve the user task.

        Hard requirements:
        - Output YAML ONLY. No Markdown fences. No commentary.
        - Output a YAML LIST of agent specs. Each list item MUST be a dict with a single top-level key: 'agent'.
        - Each agent MUST have a unique non-empty agent.class_name.
        - Keep to at most {max_agents} agents.
        - Methods must be concrete, tool-like actions.
        - If there are constraints, include at least one agent method that checks/enforces them.
        - For any code-like fields (logic.code, helper.method, test.constraints[].check): ALWAYS use a YAML literal block scalar with '|'.

        Coverage requirements (must be satisfied):
        {profile_instructions}

        User task description:
        {req.task_description}

        User files:
        {files_summary}

        Constraints (JSON):
        {constraints_str}

        YAML template schema (follow this structure and field names):
        {template_yaml}

        Now output the YAML list of agent specs.
        """
    ).strip() + "\n"


def infer_profile(req: RunRequest) -> str:
    desc = (req.task_description or "").lower()
    file_paths = " ".join([str(f.get("path", "")) for f in req.files]).lower()

    looks_tabular = any(p.endswith(".csv") for p in file_paths.split())
    has_train_test = "train.csv" in file_paths and "test.csv" in file_paths
    mentions_target = "target" in desc
    mentions_rmsle = "rmsle" in desc or "mean_squared_log_error" in desc

    if looks_tabular and (has_train_test or mentions_target) and mentions_rmsle:
        return "tabular_regression"
    if looks_tabular and (has_train_test or mentions_target) and ("auc" in desc or "logloss" in desc or "f1" in desc):
        return "tabular_classification"
    return "generic"


def build_profile_instructions(profile: str, req: RunRequest) -> str:
    if profile == "tabular_regression":
        return textwrap.dedent(
            """
            - MUST include explicit modeling steps (not just EDA): preprocessing, training, validation, and inference.
            - MUST include at least one method that computes RMSLE.
            - MUST include at least one method that trains a baseline regression model.
            - MUST include at least one method that trains a stronger model (e.g., LightGBM/XGBoost/CatBoost or a solid sklearn pipeline).
            - MUST include a method to do cross-validation or a train/val split.
            - MUST include a method to generate predictions on the eval/test dataset.
            - SHOULD include a method to save predictions to CSV in a submission-ready shape.
            """
        ).strip()
    if profile == "tabular_classification":
        return textwrap.dedent(
            """
            - MUST include explicit modeling steps (not just EDA): preprocessing, training, validation, and inference.
            - MUST include at least one method to compute the requested classification metric.
            - MUST include cross-validation or a train/val split.
            - MUST include a method to generate predictions on the eval/test dataset.
            """
        ).strip()

    # Generic: keep requirements light.
    return "- Provide a complete end-to-end plan of agents/methods required to solve the task (include implementation steps, not only analysis)."


def _flatten_text_fields(agents: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for item in agents:
        agent = item.get("agent", {}) if isinstance(item, dict) else {}
        parts.append(str(agent.get("class_name", "")))
        parts.append(str(agent.get("doc", "")))
        methods = agent.get("methods", []) if isinstance(agent.get("methods"), list) else []
        for m in methods:
            if not isinstance(m, dict):
                continue
            parts.append(str(m.get("name", "")))
            parts.append(str(m.get("doc", "")))
            logic = m.get("logic", {}) if isinstance(m.get("logic"), dict) else {}
            parts.append(str(logic.get("code", "")))
        helpers = agent.get("helpers", []) if isinstance(agent.get("helpers"), list) else []
        for h in helpers:
            if not isinstance(h, dict):
                continue
            parts.append(str(h.get("name", "")))
            parts.append(str(h.get("doc", "")))
            parts.append(str(h.get("method", "")))
    return "\n".join(parts).lower()


def check_coverage(req: RunRequest, agents: List[Dict[str, Any]]) -> Tuple[str, List[str]]:
    """Return (profile, missing_requirements). Empty missing list means OK."""
    profile = infer_profile(req)
    if profile == "generic":
        return profile, []

    text = _flatten_text_fields(agents)

    missing: List[str] = []
    # Core modeling bits
    if not re.search(r"\b(train|fit)\b", text):
        missing.append("at least one explicit training/fit step")
    if not re.search(r"\b(kfold|cross[_ -]?val|cv|train[_ -]?val|validation)\b", text):
        missing.append("a cross-validation or train/validation split step")
    if not re.search(r"\b(predict|inference)\b", text):
        missing.append("a prediction/inference step on eval/test")

    if profile == "tabular_regression":
        if "rmsle" not in text and "mean_squared_log_error" not in text:
            missing.append("RMSLE computation (or mean_squared_log_error)")
        if not re.search(r"\b(baseline|ridge|lasso|linearregression|elasticnet)\b", text):
            missing.append("a baseline regression model")
        if not re.search(r"\b(lightgbm|lgbm|xgboost|catboost|histgradientboosting|gbdt)\b", text):
            missing.append("a strong gradient-boosting style model (LightGBM/XGBoost/CatBoost/etc.)")
        if not re.search(r"\b(submission|csv|save)\b", text):
            missing.append("saving predictions (CSV/submission)")
    return profile, missing


def build_coverage_repair_prompt(
    raw_yaml: str,
    missing: List[str],
    template_yaml: str,
    req: RunRequest,
) -> str:
    missing_lines = "\n".join([f"- {m}" for m in missing])
    return textwrap.dedent(
        f"""
        The YAML below parses, but it is missing required capabilities for this task.

        Missing requirements (you MUST address all of these):
        {missing_lines}

        User task description:
        {req.task_description}

        YAML template schema (follow this structure and field names):
        {template_yaml}

        Instructions:
        - Output YAML ONLY. No Markdown fences. No commentary.
        - Return a fully revised YAML LIST of agent specs.
        - Add or modify agents/methods to cover the missing requirements.
        - Keep agents focused on action (preprocessing, training, evaluation, inference), not just EDA.
        - Ensure code-like fields use YAML literal block scalar with '|'.

        YAML to revise:
        {raw_yaml}
        """
    ).strip() + "\n"


def build_repair_prompt(raw_yaml: str, err: Exception, template_yaml: str) -> str:
    return textwrap.dedent(
        f"""
        The previous output was intended to be YAML representing a LIST of agent specs.
        Each item must be a dict with a single top-level key: 'agent'.

        It failed to parse with this error:
        {str(err)}

        Error context:
        {_extract_yaml_error_context(raw_yaml, err)}

        YAML template schema (follow this structure and field names):
        {template_yaml}

        Instructions:
        - Output YAML ONLY. No Markdown fences. No commentary.
        - Return a fully corrected YAML document.
        - Ensure code-like fields use YAML literal block scalar with '|'.

        Original YAML to repair:
        {raw_yaml}
        """
    ).strip() + "\n"


async def run_maf(
    req: RunRequest,
    template_yaml: str,
    *,
    model: str,
    api_key: str,
    client_kind: str,
    temperature: float,
    max_tokens: int,
    max_agents: int,
    repair_attempts: int,
    coverage_repair_attempts: int,
) -> str:
    # Microsoft Agent Framework
    from agent_framework.openai import OpenAIChatClient, OpenAIResponsesClient

    if client_kind == "responses":
        client: Any = OpenAIResponsesClient(model_id=model, api_key=api_key)
        options: Dict[str, Any] = {"temperature": temperature, "max_output_tokens": max_tokens}
    elif client_kind == "chat":
        client = OpenAIChatClient(model_id=model, api_key=api_key)
        options = {"temperature": temperature, "max_tokens": max_tokens}
    else:
        raise ValueError("client_kind must be 'responses' or 'chat'")

    agent = client.as_agent(
        name="oopmas_task_decomposer",
        instructions="You are an expert multi-agent system designer. Output valid YAML only.",
    )

    # Use a thread for multi-turn generation+repair.
    thread = agent.get_new_thread()

    prompt = build_generation_prompt(req, template_yaml=template_yaml, max_agents=max_agents)
    result = await agent.run(prompt, thread=thread, options=options)
    raw = strip_code_fences(result.text or "")

    if yaml is None:
        raise RuntimeError("pyyaml is not installed. Install with: pip install pyyaml")

    last_err: Exception | None = None
    for _ in range(repair_attempts + 1):
        try:
            doc = yaml.safe_load(raw)
            agents = validate_and_normalize_agents(doc)
            _profile, missing = check_coverage(req, agents)
            if missing:
                raise ValueError("Missing required capabilities: " + "; ".join(missing))
            return raw
        except Exception as e:
            last_err = e if isinstance(e, Exception) else Exception(str(e))
            if repair_attempts <= 0:
                break
            repair_prompt = build_repair_prompt(raw, last_err, template_yaml=template_yaml)
            repair_options = dict(options)
            repair_options["temperature"] = 0.0
            repair = await agent.run(repair_prompt, thread=thread, options=repair_options)
            raw = strip_code_fences(repair.text or "")
            repair_attempts -= 1

    # If YAML parses but lacks modeling coverage, do a separate repair loop that focuses on missing requirements.
    # (We only get here if the last error happened during the parsing/structure step above.)
    for _ in range(coverage_repair_attempts):
        try:
            doc = yaml.safe_load(raw)
            agents = validate_and_normalize_agents(doc)
            _profile, missing = check_coverage(req, agents)
            if not missing:
                return raw

            coverage_prompt = build_coverage_repair_prompt(raw, missing, template_yaml=template_yaml, req=req)
            coverage_options = dict(options)
            coverage_options["temperature"] = 0.0
            revised = await agent.run(coverage_prompt, thread=thread, options=coverage_options)
            raw = strip_code_fences(revised.text or "")
        except Exception as e:
            last_err = e if isinstance(e, Exception) else Exception(str(e))
            continue

    assert last_err is not None
    raise last_err


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate agent YAML specs using Microsoft Agent Framework (OpenAIChatClient)")
    ap.add_argument("--run-dir", required=True, help="Run directory like runs/<run_id>")
    ap.add_argument("--template", default="agent_temp.yaml", help="Path to agent template YAML")
    ap.add_argument("--model", default=os.getenv("OOPMAS_MODEL", "gpt-5.2"), help="Foundation model name")
    ap.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY", ""),
        help="OpenAI API key (falls back to OPENAI_API_KEY env var)",
    )
    ap.add_argument(
        "--client",
        choices=["responses", "chat"],
        default="responses",
        help="Agent Framework OpenAI client type",
    )
    ap.add_argument("--max-agents", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=2500)
    ap.add_argument("--repair-attempts", type=int, default=2)
    ap.add_argument(
        "--coverage-repair-attempts",
        type=int,
        default=2,
        help="Extra attempts to revise YAML when it parses but is missing required modeling/eval steps",
    )
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    if yaml is None:
        raise RuntimeError("pyyaml is not installed. Install with: pip install pyyaml")

    print("Loading request and template...")
    req = load_request(run_dir)
    template_yaml = load_template(Path(args.template))

    if not args.api_key:
        raise RuntimeError("Missing OpenAI API key. Set OPENAI_API_KEY or pass --api-key.")

    print("Calling Agent Framework (MAF) to generate agent specs...")
    raw = asyncio.run(
        run_maf(
            req,
            template_yaml,
            model=args.model,
            api_key=args.api_key,
            client_kind=args.client,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_agents=args.max_agents,
            repair_attempts=args.repair_attempts,
            coverage_repair_attempts=args.coverage_repair_attempts,
        )
    )

    # Save raw
    raw_path = run_dir / "agent_specs_raw.yaml"
    raw_path.write_text(raw, encoding="utf-8")

    doc = yaml.safe_load(raw)
    agents = validate_and_normalize_agents(doc)

    print(f"Generated {len(agents)} agents.")
    combined_path = run_dir / "agent_specs.yaml"
    combined_path.write_text(yaml.safe_dump(agents, sort_keys=False, allow_unicode=True), encoding="utf-8")

    out_dir = run_dir / "agent_specs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in agents:
        class_name = item["agent"]["class_name"]
        (out_dir / f"{safe_filename(class_name)}.yaml").write_text(
            yaml.safe_dump(item, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    print(json.dumps({"combined": str(combined_path), "raw": str(raw_path), "out_dir": str(out_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise
