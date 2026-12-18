from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
N = HERE.parent / "N_Constrained_Revision"
M = HERE.parent / "M_P0"
sys.path.insert(0, str(N))
from shared import digest, read, save
