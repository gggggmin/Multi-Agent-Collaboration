"""Helpers shared by the N experiments, keeping all outputs in this directory."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
M = HERE.parent / "M_P0"
sys.path.insert(0, str(M))

from common_m import ask as archived_request, digest, read, save
import common_m

# The M helper resolves its request archive through this module variable.
common_m.HERE = HERE
