"""Runs tools/convert's unittest suite against the sm_86 converter twins, as the build uses them: the twin modules
(amperite/sm86/tools/convert) are imported up front, so a test module's own sys.path edit cannot swap them back for
upstream's copies.  Run from the repository root."""
import os
import sys
import unittest

# converter tests fork worker processes; a forked child that runs threaded BLAS can deadlock
os.environ["OPENBLAS_NUM_THREADS"] = "1"

# the guard: converter tests start worker processes, which import this script again on Windows
if __name__ == "__main__":
    root = os.getcwd()
    twins = os.path.join(root, "amperite", "sm86", "tools", "convert")
    sys.path[:0] = [twins, os.path.join(root, "tools", "convert")]
    for f in sorted(os.listdir(twins)):
        if f.endswith(".py") and not f.startswith("test_"):
            __import__(f[:-3])
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.discover("tools/convert", pattern="test_*.py"))
    sys.exit(not result.wasSuccessful())
