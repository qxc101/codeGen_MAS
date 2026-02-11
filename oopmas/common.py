"""OOPMAS shared utilities.

Factored out of generate_agent_specs_maf.py / generate_agent_specs_llm.py
so that all pipeline steps can reuse them without duplication.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class RunRequest:
    """Normalized user request loaded from runs/<run_id>/request.json."""
    run_id: str
    created_utc: str
    task_description: str
    domain: str
    files: List[Dict[str, Any]]
    constraints: Dict[str, Any]


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def read_json(path: Path) -> Dict[str, Any]:
    """Read a JSON file and return a dict."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_request(run_dir: Path) -> RunRequest:
    """Load request.json from a run directory into a RunRequest."""
    data = read_json(Path(run_dir) / "request.json")
    return RunRequest(
        run_id=data["run_id"],
        created_utc=data.get("created_utc", ""),
        task_description=data.get("task_description", ""),
        domain=data.get("domain", "general"),
        files=data.get("files", []) or [],
        constraints=data.get("constraints", {}) or {},
    )


def load_template(template_path: Path) -> str:
    """Read a YAML template file and return its text."""
    txt = Path(template_path).read_text(encoding="utf-8")
    if not txt.strip():
        raise ValueError(f"Empty template: {template_path}")
    return txt


# ---------------------------------------------------------------------------
# String helpers
# ---------------------------------------------------------------------------

def safe_filename(name: str) -> str:
    """Sanitize a string into a safe filename."""
    name = name.strip()
    name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)
    return name or "unnamed"


def strip_code_fences(s: str) -> str:
    """Remove Markdown code fences (```lang ... ```) from LLM output."""
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", s)
        s = re.sub(r"\n```\s*$", "", s)
    return s.strip() + "\n"


# ---------------------------------------------------------------------------
# Agent spec loading
# ---------------------------------------------------------------------------

def load_agent_specs(specs_path: Path) -> List[Dict[str, Any]]:
    """Load and return the list of agent spec dicts from a YAML file."""
    if yaml is None:
        raise RuntimeError("pyyaml is not installed. Install with: pip install pyyaml")
    text = Path(specs_path).read_text(encoding="utf-8")
    doc = yaml.safe_load(text)
    if not isinstance(doc, list):
        raise ValueError(f"Expected a YAML list in {specs_path}, got {type(doc).__name__}")
    return doc


def load_code_files(code_dir: Path) -> Dict[str, str]:
    """Read all .py files in a directory and return {filename: source_code}."""
    code_dir = Path(code_dir)
    files: Dict[str, str] = {}
    if not code_dir.is_dir():
        return files
    for p in sorted(code_dir.glob("*.py")):
        files[p.name] = p.read_text(encoding="utf-8")
    return files


def extract_methods_from_specs(agents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flatten all methods from all agents into a single list with agent context."""
    methods = []
    for item in agents:
        agent = item.get("agent", {}) if isinstance(item, dict) else {}
        class_name = agent.get("class_name", "")
        for m in agent.get("methods", []) or []:
            if isinstance(m, dict):
                m_copy = dict(m)
                m_copy["_agent_class"] = class_name
                methods.append(m_copy)
    return methods


def extract_code_refs(agents: List[Dict[str, Any]]) -> List[str]:
    """Extract all code file paths referenced in logic.code, helper.method,
    and test.constraints[].check fields across all agents."""
    refs: List[str] = []
    for item in agents:
        agent = item.get("agent", {}) if isinstance(item, dict) else {}
        for m in agent.get("methods", []) or []:
            if not isinstance(m, dict):
                continue
            logic = m.get("logic", {})
            if isinstance(logic, dict):
                code_ref = logic.get("code", "")
                if code_ref and "/" in str(code_ref):
                    refs.append(str(code_ref))
            for c in (m.get("test", {}) or {}).get("constraints", []) or []:
                if isinstance(c, dict):
                    check = c.get("check", "")
                    if check and "/" in str(check):
                        refs.append(str(check))
        for h in agent.get("helpers", []) or []:
            if isinstance(h, dict):
                method_ref = h.get("method", "")
                if method_ref and "/" in str(method_ref):
                    refs.append(str(method_ref))
    return refs
