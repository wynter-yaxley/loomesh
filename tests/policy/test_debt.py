from textwrap import dedent

import pytest

from tools.debt import check, metrics


def test_debt_ratchet():
    key = "legacy.py:parse:complexity"
    old, lower = {key: 19}, {key: 14}
    check(old, old, old)
    check(lower, lower, old)
    check({}, {}, old)
    for current, ledger, base in [(old, old, lower), (lower, old, old), (old, old, {}), ({}, old, old)]:
        with pytest.raises(ValueError):
            check(current, ledger, base)


def test_structure_metrics():
    program = dedent("""
        async def load(a, b, c, d, e, f, g, h, i):
            if a:
                for item in b:
                    if c:
                        while d:
                            if e:
                                return item
    """)
    path = "tools/sample.py"
    assert metrics(path, program, {(path, 2): 14}) == {
        f"{path}:load:parameters": 9,
        f"{path}:load:depth": 5,
        f"{path}:load:complexity": 14,
    }
    body = "def f():\n" + "    # ignored\n" * 100 + "    a = 1\n" * 80
    assert metrics(path, body, {}) == {f"{path}:f:function": 81}
    assert metrics(path, "x = 1\n" * 501, {}) == {f"{path}:module": 501}
    with pytest.raises(ValueError, match="untyped"):
        metrics("src/loomesh/core.py", program, {})
    with pytest.raises(ValueError, match="untyped"):
        metrics("src/loomesh/applications/stages/prepare_photo.py", "def main(): pass", {})
