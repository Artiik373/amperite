# tools/convert/conftest.py - run the converter tests against the sm_86 twins when they exist, as the build does.
# Import the twins up front so a test module's own sys.path edit cannot swap them back for upstream's copies.
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
TWINS = ROOT / "amperite" / "sm86" / "tools" / "convert"
if TWINS.is_dir():
    sys.path[:0] = [str(TWINS), str(Path(__file__).resolve().parent)]
    for _f in sorted(TWINS.glob("*.py")):
        if not _f.name.startswith("test_"):
            __import__(_f.stem)
