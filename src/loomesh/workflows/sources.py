"""Hash the package sources used by each stage without executing stage code."""

import ast
import hashlib
from collections.abc import Callable, Iterator
from functools import cache, lru_cache
from importlib.util import resolve_name
from pathlib import Path


@lru_cache(maxsize=128)
def _imports(source: bytes, parent: str) -> tuple[str, ...]:
    # A file is always re-read. Only identical content and package context share parsed imports.
    return tuple(_import_names(source, parent))


def _import_names(source: bytes, parent: str) -> Iterator[str]:
    tree = ast.parse(source)
    # Stage modules cannot import the driver. Only eager package imports run on startup.
    if parent == "loomesh":
        tree.body = [
            node
            for node in tree.body
            if not (
                (isinstance(node, ast.FunctionDef) and node.name == "__getattr__")
                or (
                    isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name)
                    and node.test.id == "TYPE_CHECKING"
                )
            )
        ]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), parent)
            yield base
            yield from (base + "." + alias.name for alias in node.names)


def source_digests(package: Path) -> Callable[[str, tuple[str, ...]], dict[str, str]]:
    return dependency_index(
        {p.relative_to(package).as_posix(): p.read_bytes() for p in package.rglob("*.py")}
    )


def dependency_index(files: dict[str, bytes]) -> Callable[[str, tuple[str, ...]], dict[str, str]]:
    """Resolve the same package-relative dependency set on disk and inside a wheel."""
    modules = {
        ("loomesh." + name[:-3].replace("/", ".")).removesuffix(".__init__"): name for name in files
    }
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}

    @cache
    def dependencies(source: str) -> set[str]:
        parent = ".".join(("loomesh", *Path(source).parent.parts))
        paths = {modules[name] for name in _imports(files[source], parent) if name in modules}
        # Importing a nested entry point also executes each parent package.
        parts = parent.split(".")
        paths.update(modules[".".join(parts[:i])] for i in range(1, len(parts) + 1))
        return paths

    def collect(script: str, flags: tuple[str, ...]) -> dict[str, str]:
        pending = [script]
        visited = set()
        while pending:
            current = pending.pop()
            if current not in visited:
                visited.add(current)
                edges = dependencies(current)
                if current == "applications/stages/flatten_surface.py" and "--ply-only" in flags:
                    # This import is local to the optional display branch.
                    edges = edges - {"workflows/flat_assets.py"}
                if current == "workflows/global_alignment.py" and "--coarse-only" in flags:
                    edges = edges - {
                        "core/registration/diagnostics.py",
                        "workflows/alignment_preview.py",
                    }
                pending.extend(edges)
        visited.discard(script)
        return {name: hashes[name] for name in sorted(visited)}

    return collect
