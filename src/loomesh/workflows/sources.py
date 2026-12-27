"""Hash the package sources used by each stage without executing stage code."""

import ast
from collections.abc import Callable, Iterator
from functools import cache
from importlib.util import resolve_name
from pathlib import Path

from loomesh.core.files import digest


def _imports(source: Path, parent: str) -> Iterator[str]:
    for node in ast.walk(ast.parse(source.read_bytes())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), parent)
            yield base
            yield from (base + "." + alias.name for alias in node.names)


def source_digests(package: Path) -> Callable[[str], dict[str, str]]:
    """Index local package imports once per plan. Never reuse hashes across runs."""
    modules = {
        "loomesh." + ".".join(p.relative_to(package).with_suffix("").parts).removesuffix(".__init__"): p
        for p in package.rglob("*.py")
    }
    checksum = cache(digest)

    @cache
    def dependencies(source: Path) -> set[Path]:
        parent = ".".join(("loomesh", *source.parent.relative_to(package).parts))
        paths = {modules[name] for name in _imports(source, parent) if name in modules}
        # Python also runs package initializers on the way to a submodule.
        if source.parent != package:
            paths.add(source.parent / "__init__.py")
        return paths

    def collect(script: str) -> dict[str, str]:
        pending = [package / script]
        visited = set()
        while pending:
            current = pending.pop()
            if current not in visited:
                visited.add(current)
                pending.extend(dependencies(current))
        visited.discard(package / script)
        return {p.relative_to(package).as_posix(): checksum(p) for p in sorted(visited)}

    return collect
