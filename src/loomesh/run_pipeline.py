"""Preserve the script and python -m entry points for scan fusion."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.applications.cli import from_args as from_args
from loomesh.applications.cli import main as main
from loomesh.applications.cli import parser as parser

if __name__ == "__main__":
    main()
