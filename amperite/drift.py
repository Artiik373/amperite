#!/usr/bin/env python3
"""List the Basalt files Amperite changes whose upstream copy moved since Amperite last reconciled with them.

    python3 amperite/drift.py                 # table of drifted files against upstream/main
    python3 amperite/drift.py --diff          # plus the upstream diff of each (what to port)
    python3 amperite/drift.py --bump          # after porting: set every ported_from to the upstream tip

amperite/overrides.toml lists the files and the Basalt commit each was last reconciled with. Run it after every
`git merge upstream/main`; it needs only git and Python 3.11+.
"""
import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "amperite" / "overrides.toml"


def git(*args, check=True):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", default="upstream/main", help="the Basalt ref to compare against")
    ap.add_argument("--diff", action="store_true", help="print each drifted file's upstream diff")
    ap.add_argument("--bump", action="store_true", help="record the upstream tip as ported_from for every file")
    a = ap.parse_args()

    tip = git("rev-parse", "--short=8", a.upstream).strip()
    entries = tomllib.loads(TABLE.read_text())["file"]
    drifted = 0
    for e in entries:
        stat = git("diff", "--numstat", f"{e['ported_from']}..{a.upstream}", "--", e["path"], check=False).split()
        if not stat:
            continue
        drifted += 1
        plus, minus = stat[0], stat[1]
        print(f"{e['kind']:15} +{plus:>4} -{minus:>4}  {e['path']}  (upstream changed since {e['ported_from']})")
        if a.diff:
            print(git("diff", f"{e['ported_from']}..{a.upstream}", "--", e["path"], check=False))
    print(f"\n{drifted} of {len(entries)} listed files changed upstream since their ported_from commit ({a.upstream} = {tip})")
    if a.bump:
        text = TABLE.read_text()
        TABLE.write_text(re.sub(r'(ported_from = ")[0-9a-f]+(")', rf"\g<1>{tip}\g<2>", text))
        print(f"ported_from set to {tip} for all {len(entries)} files")
    return 1 if drifted and not a.bump else 0


if __name__ == "__main__":
    sys.exit(main())
