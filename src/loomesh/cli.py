"""Console entry point for the ``loomesh`` command."""

from __future__ import annotations

from loomesh.applications.cli import main as _run_main


def main() -> None:
    _run_main()


if __name__ == "__main__":
    main()
