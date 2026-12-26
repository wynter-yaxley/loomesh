"""Review the current tree and forbid any increase over the parent commit's limits."""

import argparse
import ast
import io
import json
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tools/debt.json"
LIMITS = {"module": 500, "function": 80, "parameters": 8, "depth": 4, "complexity": 10}
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = (*FUNCTIONS, ast.ClassDef)
BLOCKS = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.Match)


def code_lines(source, tree):
    """Count physical lines containing code, excluding standalone documentation."""
    doc_lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, *SCOPES)) and ast.get_docstring(node) is not None:
            doc = node.body[0]
            doc_lines.update(range(doc.lineno, doc.end_lineno + 1))
    blank = {
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.COMMENT,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
    }
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return {t.start[0] for t in tokens if t.type not in blank} - doc_lines


def nesting(node):
    children = (child for child in ast.iter_child_nodes(node) if not isinstance(child, SCOPES))
    return int(isinstance(node, BLOCKS)) + max((nesting(child) for child in children), default=0)


def arguments(fn):
    args = fn.args
    params = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    params.extend(a for a in (args.vararg, args.kwarg) if a)
    return [a for a in params if a.arg not in ("self", "cls")]


def scopes(tree, prefix=""):
    for node in ast.iter_child_nodes(tree):
        name = prefix
        if isinstance(node, SCOPES):
            name = f"{prefix}.{node.name}" if prefix else node.name
            yield name, node
        yield from scopes(node, name)


def metrics(path, source, complexities):
    tree = ast.parse(source)
    lines = code_lines(source, tree)
    values = {f"{path}:module": len(lines)}
    for name, fn in scopes(tree):
        if not isinstance(fn, FUNCTIONS):
            continue
        prefix = f"{path}:{name}:"
        params = arguments(fn)
        values[prefix + "function"] = sum(fn.lineno <= n <= fn.end_lineno for n in lines)
        values[prefix + "depth"] = nesting(fn)
        values[prefix + "parameters"] = len(params)
        values[prefix + "complexity"] = complexities.pop((path, fn.lineno), 0)
        if public_api(path, name, fn) and (not fn.returns or any(not a.annotation for a in params)):
            raise ValueError(f"untyped public API: {path}:{name}")
    return {k: v for k, v in values.items() if v > LIMITS[k.rsplit(":", 1)[1]]}


def public_api(path, name, fn):
    if not path.startswith("src/loomesh/") or Path(path).name.startswith("step"):
        return False
    if fn.name.startswith("_") or ("." in name and not name[0].isupper()):
        return False
    return name.count(".") <= 1


def ruff_counts():
    cmd = [
        sys.executable,
        "-m",
        "ruff",
        "check",
        "--no-cache",
        "--no-respect-gitignore",
        "--select",
        "C901",
        "--ignore-noqa",
        "--output-format",
        "json",
        "--exit-zero",
        "--config",
        f"lint.mccabe.max-complexity={LIMITS['complexity']}",
        "src",
        "tests",
        "tools",
    ]
    results = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    counts = {}
    for item in results:
        match = re.search(r"\((\d+) > \d+\)", item["message"])
        if item["code"] != "C901" or not match:
            raise ValueError(item["message"])
        path = Path(item["filename"]).relative_to(ROOT).as_posix()
        counts[path, item["location"]["row"]] = int(match[1])
    return counts


def check(actual, declared, previous):
    if actual != declared:
        changed = sorted(set(actual.items()) ^ set(declared.items()))
        raise ValueError(f"debt ledger out of date: {changed}")
    for key, value in actual.items():
        if value > previous.get(key, 0):
            raise ValueError(f"new or increased debt: {key} = {value}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", help="trusted revision for the previous baseline")
    parser.add_argument("--write", action="store_true", help="only lower or remove entries")
    args = parser.parse_args()
    complexities = ruff_counts()
    actual = {}
    for folder in ("src", "tests", "tools"):
        for path in (ROOT / folder).rglob("*.py"):
            name = path.relative_to(ROOT).as_posix()
            actual.update(metrics(name, path.read_text(encoding="utf-8-sig"), complexities))
    if complexities:
        raise ValueError(f"unmatched complexity findings: {complexities}")
    declared = json.loads(BASELINE.read_bytes())
    previous = declared
    if args.base:
        previous = json.loads(
            subprocess.check_output(["git", "show", f"{args.base}:tools/debt.json"], cwd=ROOT)
        )
    check(actual, actual if args.write else declared, previous)
    if args.write:
        BASELINE.write_text(
            json.dumps(actual, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n"
        )
    print(f"Debt checked: {len(actual)} grandfathered measurements")


if __name__ == "__main__":
    main()
