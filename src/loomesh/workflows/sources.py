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
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), parent)
            yield base
            yield from (base + "." + alias.name for alias in node.names)


def source_digests(package: Path) -> Callable[[str], dict[str, str]]:
    return dependency_index(
        {p.relative_to(package).as_posix(): p.read_bytes() for p in package.rglob("*.py")}
    )


def dependency_index(files: dict[str, bytes]) -> Callable[[str], dict[str, str]]:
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

    def collect(script: str) -> dict[str, str]:
        pending = [script]
        visited = set()
        while pending:
            current = pending.pop()
            if current not in visited:
                visited.add(current)
                pending.extend(dependencies(current))
        visited.discard(script)
        return {name: hashes[name] for name in sorted(visited)}

    return collect
