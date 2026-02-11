"""Validate a generated workflow Python script.

Checks:
1. Syntactically valid Python (ast.parse)
2. All agent method code files are imported/called
3. Data file paths from request.json appear in the code
4. Constraint-check functions are called
5. Has a main() function
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


def validate_syntax(code: str) -> Tuple[bool, str]:
    """Check that code is syntactically valid Python.

    Returns (True, "") on success, (False, error_message) on failure.
    """
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, f"SyntaxError at line {e.lineno}: {e.msg}"


def _collect_names_from_ast(code: str) -> Tuple[set, set, set]:
    """Parse code and return (imported_names, called_functions, string_literals)."""
    tree = ast.parse(code)
    imported: set = set()
    called: set = set()
    strings: set = set()

    for node in ast.walk(tree):
        # from X import Y
        if isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module)
            for alias in node.names:
                imported.add(alias.name)
        # import X
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        # function calls
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called.add(node.func.attr)
        # string literals (for checking file paths)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.add(node.value)

    return imported, called, strings


def check_method_coverage(
    code: str,
    agents: List[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Check that all agent method functions are imported and called.

    Returns (covered_methods, missing_methods).
    """
    _, called, _ = _collect_names_from_ast(code)

    # Also check raw text — LLM might call functions in ways AST doesn't catch
    code_lower = code.lower()

    all_methods: List[str] = []
    for item in agents:
        agent = item.get("agent", {}) if isinstance(item, dict) else {}
        for m in agent.get("methods", []) or []:
            if isinstance(m, dict) and m.get("name"):
                all_methods.append(m["name"])

    covered = []
    missing = []
    for name in all_methods:
        if name in called or name in code_lower:
            covered.append(name)
        else:
            missing.append(name)

    return covered, missing


def check_file_paths(
    code: str,
    files: List[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Check that data file paths from request.json appear in the workflow.

    Returns (found_paths, missing_paths).
    """
    _, _, strings = _collect_names_from_ast(code)
    # Also check raw text for paths
    found = []
    missing = []
    for f in files:
        path = str(f.get("path", ""))
        if not path:
            continue
        if path in code:
            found.append(path)
        else:
            # Check if the basename is used (common pattern)
            basename = Path(path).name
            if basename in code:
                found.append(path)
            else:
                missing.append(path)
    return found, missing


def check_constraint_functions(
    code: str,
    agents: List[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Check that constraint-checking functions are called.

    Returns (found_checks, missing_checks).
    """
    _, called, _ = _collect_names_from_ast(code)

    check_funcs: List[str] = []
    for item in agents:
        agent = item.get("agent", {}) if isinstance(item, dict) else {}
        for m in agent.get("methods", []) or []:
            if not isinstance(m, dict):
                continue
            for c in (m.get("test", {}) or {}).get("constraints", []) or []:
                if isinstance(c, dict):
                    check_ref = str(c.get("check", ""))
                    # Extract function name from path like "code/check_rmsle_threshold.py"
                    if "/" in check_ref and check_ref.endswith(".py"):
                        func_name = Path(check_ref).stem
                        check_funcs.append(func_name)

    found = []
    missing = []
    for fn in check_funcs:
        if fn in called or fn in code:
            found.append(fn)
        else:
            missing.append(fn)

    return found, missing


def check_has_main(code: str) -> bool:
    """Check that the code defines a main() function."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            return True
    return False


def check_has_main_guard(code: str) -> bool:
    """Check for if __name__ == '__main__' guard."""
    return '__name__' in code and '__main__' in code


def validate_workflow(
    code: str,
    agents: List[Dict[str, Any]],
    files: List[Dict[str, Any]],
    strict: bool = False,
) -> Tuple[bool, List[str]]:
    """Run all validation checks and return (passed, list_of_issues).

    If strict=True, missing optional checks (constraint functions) also fail.
    """
    issues: List[str] = []

    # 1. Syntax
    ok, err = validate_syntax(code)
    if not ok:
        issues.append(f"SYNTAX ERROR: {err}")
        return False, issues  # Can't continue without valid syntax

    # 2. main() function
    if not check_has_main(code):
        issues.append("MISSING: No main() function defined.")

    if not check_has_main_guard(code):
        issues.append("MISSING: No `if __name__ == '__main__'` guard.")

    # 3. Method coverage
    covered, missing_methods = check_method_coverage(code, agents)
    if missing_methods:
        issues.append(
            f"MISSING METHODS ({len(missing_methods)}/{len(covered)+len(missing_methods)}): "
            f"{', '.join(missing_methods)}"
        )

    # 4. File paths
    found_paths, missing_paths = check_file_paths(code, files)
    if missing_paths:
        issues.append(
            f"MISSING FILE PATHS: {', '.join(missing_paths)}"
        )

    # 5. Constraint check functions
    found_checks, missing_checks = check_constraint_functions(code, agents)
    if missing_checks:
        msg = f"MISSING CONSTRAINT CHECKS: {', '.join(missing_checks)}"
        if strict:
            issues.append(msg)
        else:
            issues.append(f"WARNING: {msg}")

    passed = not any(
        issue.startswith("SYNTAX") or issue.startswith("MISSING")
        for issue in issues
        if not issue.startswith("WARNING")
    )
    return passed, issues


def build_validation_report(issues: List[str]) -> str:
    """Format validation issues into a human-readable report."""
    if not issues:
        return "All checks passed."
    lines = ["Workflow validation issues:"]
    for i, issue in enumerate(issues, 1):
        lines.append(f"  {i}. {issue}")
    return "\n".join(lines)
