#!/usr/bin/env python3
"""List the Basalt files Amperite changes whose upstream copy moved since Amperite last reconciled with them.

    python3 amperite/drift.py                           # table of drifted files against upstream/main (or basalt/main)
    python3 amperite/drift.py --kind twin --diff        # drifted twins with their upstream diff
    python3 amperite/drift.py --from 2e7b482a --upstream v0.10.0 --kind twin
    python3 amperite/drift.py --check                   # validate overrides.toml, twins.cmake, and direct-include bypasses
    python3 amperite/drift.py --bump                    # after porting: set every ported_from to the upstream tip

amperite/overrides.toml lists the files and the Basalt commit each was last reconciled with. Run it after every
`git merge upstream/main`; it needs only git and Python 3.11+.
"""
import argparse
import re
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "amperite" / "overrides.toml"
TWINS_CMAKE = ROOT / "amperite" / "twins.cmake"

# Upstream files known to directly #include a source shadowed by twins.cmake (must stay Ampere-clean).
KNOWN_BYPASSES = {
    ("src/models/qwen4exp/kernels/dec_moe_prelude.cuh", "src/kernels/cuda/iq_kernels.cu"),
}


def git(*args, check=True):
    r = subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and r.returncode:
        sys.exit(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def default_upstream():
    for ref in ("upstream/main", "basalt/main"):
        r = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--verify", "-q", ref],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            return ref
    return "upstream/main"


def twin_cmake_pairs():
    txt = TWINS_CMAKE.read_text(encoding="utf-8")
    body = txt.split("set(AMPERITE_TWINS", 1)[1].split(")", 1)[0]
    return re.findall(r"^\s*(\S+)\s+(\S+)\s*$", body, re.M)


def check_consistency(entries):
    problems = 0
    counts = Counter(e["path"] for e in entries)
    for path, n in sorted(counts.items()):
        if n > 1:
            print(f"ERROR: duplicate overrides.toml entry ({n}x): {path}")
            problems += 1

    pairs = twin_cmake_pairs()
    cm_origs = {a for a, _ in pairs}
    ov_twins_src = {
        e["path"]
        for e in entries
        if e["kind"] == "twin"
        and e["path"].startswith(("src/", "tests/"))
        and not e["path"].endswith((".cuh", ".hpp", ".h", ".inc"))
    }
    for path in sorted(cm_origs - ov_twins_src):
        print(f"ERROR: in twins.cmake but missing kind=\"twin\" in overrides.toml: {path}")
        problems += 1
    for path in sorted(ov_twins_src - cm_origs):
        print(f"ERROR: kind=\"twin\" in overrides.toml but missing from twins.cmake: {path}")
        problems += 1

    for orig, twin in pairs:
        if not (ROOT / orig).exists():
            print(f"ERROR: twins.cmake original missing on disk: {orig}")
            problems += 1
        if not (ROOT / "amperite" / "sm86" / twin).exists():
            print(f"ERROR: twins.cmake twin missing on disk: amperite/sm86/{twin}")
            problems += 1

    for e in entries:
        if e["kind"] == "twin":
            twin = e.get("twin")
            if not twin or not (ROOT / twin).exists():
                print(f"ERROR: overrides.toml twin missing on disk: {e['path']} -> {twin}")
                problems += 1
        elif e["kind"] == "twin-candidate" and e["path"].startswith("src/"):
            cand = ROOT / "amperite" / "sm86" / e["path"].removeprefix("src/")
            if cand.exists():
                print(f"ERROR: stale twin-candidate already has twin on disk: {e['path']}")
                problems += 1

    # Detect direct #include of a file shadowed by twins.cmake.
    by_name = {Path(a).name: a for a, _ in pairs}
    src_root = ROOT / "src"
    if src_root.exists():
        for p in src_root.rglob("*"):
            if p.suffix not in (".c", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc"):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r'#\s*include\s+"([^"]+)"', txt):
                inc = m.group(1)
                base = Path(inc).name
                if base not in by_name or ("/" not in inc and not inc.endswith((".cu", ".cpp"))):
                    continue
                target = (p.parent / inc).resolve()
                expected = (ROOT / by_name[base]).resolve()
                if target != expected:
                    continue
                rel = p.relative_to(ROOT).as_posix()
                key = (rel, by_name[base])
                if key in KNOWN_BYPASSES:
                    print(f"NOTE: known twins.cmake bypass: {rel} -> {by_name[base]}")
                else:
                    print(f"ERROR: direct include bypasses twins.cmake: {rel} includes {inc} -> {by_name[base]}")
                    problems += 1

    if problems:
        print(f"\ncheck failed: {problems} problem(s)")
        return 1
    print(f"check ok: {len(entries)} overrides, {len(pairs)} twins.cmake pairs")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", default=None, help="the Basalt ref to compare against (default: upstream/main or basalt/main)")
    ap.add_argument("--from", dest="base_ref", default=None, help="override each entry's ported_from with this ref")
    ap.add_argument("--kind", choices=("twin", "patch", "twin-candidate"), default=None, help="filter by override kind")
    ap.add_argument("--diff", action="store_true", help="print each drifted file's upstream diff")
    ap.add_argument("--check", action="store_true", help="validate overrides.toml, twins.cmake, and include bypasses")
    ap.add_argument("--bump", action="store_true", help="record the upstream tip as ported_from for every file")
    a = ap.parse_args()

    entries = tomllib.loads(TABLE.read_text(encoding="utf-8"))["file"]
    if a.check:
        return check_consistency(entries)

    upstream = a.upstream or default_upstream()
    tip = git("rev-parse", "--short=8", upstream).strip()
    selected = [e for e in entries if a.kind is None or e["kind"] == a.kind]
    drifted = 0
    for e in selected:
        base = a.base_ref or e["ported_from"]
        stat = git("diff", "--numstat", f"{base}..{upstream}", "--", e["path"], check=False).split()
        if not stat:
            continue
        drifted += 1
        plus, minus = stat[0], stat[1]
        print(f"{e['kind']:15} +{plus:>4} -{minus:>4}  {e['path']}  (upstream changed since {base})")
        if a.diff:
            print(git("diff", f"{base}..{upstream}", "--", e["path"], check=False))
    scope = f" (kind={a.kind})" if a.kind else ""
    print(f"\n{drifted} of {len(selected)} listed files{scope} changed upstream ({upstream} = {tip})")
    if a.bump:
        if a.kind:
            sys.exit("--bump applies to all entries; omit --kind")
        text = TABLE.read_text(encoding="utf-8")
        TABLE.write_text(re.sub(r'(ported_from = ")[0-9a-f]+(")', rf"\g<1>{tip}\g<2>", text), encoding="utf-8")
        print(f"ported_from set to {tip} for all {len(entries)} files")
    return 1 if drifted and not a.bump else 0


if __name__ == "__main__":
    sys.exit(main())
