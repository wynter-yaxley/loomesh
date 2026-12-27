"""Check source names and import boundaries without loading product code."""

import ast
import re
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/loomesh"
IDENTIFIER = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
ENTRY_POINTS = {
    "step1_decode_dng",
    "step2_ply_features",
    "step3_align_and_map",
    "step3_finalize_and_map",
    "step4_render_3d",
    "step5_build_glb_assets",
    "step5_pack_and_verify_glb",
    "step6_flatten_cloth",
    "step6_pack_and_verify_flat_glb",
    "step_display",
    "step_portable",
}
PUBLIC_ROOT = {
    "__init__",
    "cli",
    "pipeline",
    "run_pipeline",
    "paths",
    "contracts",
    "geometry",
    "io_ply",
    "warp",
    "manifest",
    "options",
    "asset_checks",
    "display",
    "portable",
    "radiometry",
    "registration",
    "surface",
}
FOUNDATIONS = {"core.contracts", "core.files", "core.geometry", "core.filters", "core.io_ply"}
LAYERS = {"core": 0, "workflows": 1, "applications": 2}
TEXT_FILES = {
    ".gitattributes",
    ".gitignore",
    "README.md",
    "README.zh-CN.md",
    "LICENSE",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
}


def _placeholder(part):
    return any(
        token in {"utils", "misc", "new", "final", "pro", "backup", "tmp"}
        or re.fullmatch(r"v[0-9]+", token)
        for token in part.split("_")
    )


def _python_name(path):
    if path.suffix != ".py" or path.stem.endswith("_test"):
        return False
    if path.stem not in {"__init__", "__main__"} and not IDENTIFIER.fullmatch(path.stem):
        return False
    if any(not IDENTIFIER.fullmatch(p) for p in path.parts[:-1]):
        return False
    if path.parts[0] == "tests":
        return (
            path.stem.startswith("test_")
            or path.name in {"conftest.py", "__init__.py"}
            or path.stem in {"support", "fixtures", "probe"}
            or path.stem.endswith("_probe")
        )
    if any(_placeholder(part) for part in (*path.parts[:-1], path.stem)):
        return False
    if path.parent.as_posix() == "src/loomesh":
        return path.stem in PUBLIC_ROOT | ENTRY_POINTS
    if re.match(r"step_?\d", path.stem):
        return False
    return path.parts[:2] != ("src", "loomesh") or path.parts[2] in LAYERS


def valid_path(name):
    path = PurePosixPath(name)
    if name in TEXT_FILES:
        return True
    if path.suffix.lower() == ".py":
        return _python_name(path)
    if path.parts[0] == "docs" and path.suffix in {".md", ".json"}:
        return bool(re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", path.stem))
    return bool(re.fullmatch(r"[a-z][a-z0-9]*(?:[_-][a-z0-9]+)*\.[a-z0-9]+", path.name))


def check_filenames(paths):
    bad = sorted(name for name in paths if not valid_path(name))
    if bad:
        raise ValueError("invalid repository names: " + ", ".join(bad))


def sources():
    return {
        ".".join(p.relative_to(PACKAGE).with_suffix("").parts): p.read_text(encoding="utf-8-sig")
        for p in PACKAGE.rglob("*.py")
    }


def _imports(name, code):
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parents = ["loomesh", *name.split(".")[: -node.level]]
                base = ".".join([*parents, base] if base else parents)
            yield base
            for a in node.names:
                yield f"{base}.{a.name}"


def _resolve(module, modules):
    if module == "loomesh":
        return "__init__" if "__init__" in modules else None
    if not module.startswith("loomesh."):
        return None
    path = module.removeprefix("loomesh.")
    if path in modules:
        return path
    if path + ".__init__" in modules:
        return path + ".__init__"
    return None


def _check_import(name, module):
    layer = name.split(".")[0]
    base = module.split(".")[0]
    if base in {"tools", "tests"}:
        raise ValueError(f"{name} imports {module}")
    if layer in {"core", "geometry", "warp", "io_ply", "contracts", "paths"} and base in {
        "bpy",
        "torch",
        "subprocess",
        "argparse",
    }:
        raise ValueError(f"{name} imports {module}")
    if layer == "workflows" and base in {"bpy", "torch", "argparse"}:
        raise ValueError(f"{name} imports {module}")


def _check_edge(name, dep):
    origin, target = name.split(".")[0], dep.split(".")[0]
    if name in FOUNDATIONS and dep not in FOUNDATIONS:
        raise ValueError(f"foundation {name} imports {dep}")
    if dep in ENTRY_POINTS:
        raise ValueError(f"entry point {name} imports {dep}")
    if origin in LAYERS:
        if target == "pipeline" and origin == "applications":
            return
        if LAYERS.get(target, 3) > LAYERS[origin]:
            raise ValueError(f"{name} imports higher-level {dep}")
    elif origin not in ENTRY_POINTS | {"cli", "run_pipeline", "options"} and target in {
        "cli",
        "applications",
    }:
        raise ValueError(f"{name} imports higher-level {dep}")


def check_layers(modules):
    graph = {name: set() for name in modules}
    for name, code in modules.items():
        for module in _imports(name, code):
            _check_import(name, module)
            dep = _resolve(module, modules)
            if dep:
                _check_edge(name, dep)
                graph[name].add(dep)
    done = set()

    def visit(name, stack):
        if name in stack:
            raise ValueError(f"cycle involving {name}")
        if name not in done:
            for dep in graph[name]:
                visit(dep, stack | {name})
            done.add(name)

    for name in graph:
        visit(name, set())
    return graph


def tracked_paths():
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
    )
    return paths.decode("utf8").strip("\0").split("\0")


if __name__ == "__main__":
    check_filenames(tracked_paths())
    graph = check_layers(sources())
    print(f"Verified file names, boundaries and cycles across {len(graph)} modules.")
