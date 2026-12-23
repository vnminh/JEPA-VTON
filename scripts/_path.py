"""Make `jepa_vton` importable when a script is run as `python scripts/x.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
