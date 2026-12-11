"""Make the cellsweep package importable when pytest runs from the repository root."""
import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # quiet OpenCV before it is imported

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
