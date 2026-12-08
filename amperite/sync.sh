#!/usr/bin/env bash
# Merge upstream Basalt into a sync branch and write a report; used by .github/workflows/upstream-sync.yml, and runnable
# by hand:  amperite/sync.sh [base-branch=main] [out-dir=sync-out]
#
# Writes <out>/status (uptodate | clean | conflict) and <out>/report.md. On "clean" it leaves the merge committed on the
# local branch sync/upstream (the caller pushes it); on "conflict" or "uptodate" it changes nothing but the out dir.
set -euo pipefail
cd "$(dirname "$0")/.."
base=${1:-main}
out=${2:-sync-out}
mkdir -p "$out"

git remote get-url upstream >/dev/null 2>&1 || git remote add upstream https://github.com/jesdga95/basalt
git config merge.ours.driver true   # README.md keeps Amperite's (.gitattributes)
git fetch -q upstream main
git fetch -q origin "$base"

if git merge-base --is-ancestor upstream/main "origin/$base"; then
  echo uptodate > "$out/status"
  echo "Amperite already contains upstream/main ($(git rev-parse --short=8 upstream/main))." > "$out/report.md"
  exit 0
fi

tip=$(git rev-parse --short=8 upstream/main)
count=$(git rev-list --count "origin/$base..upstream/main")
{
  echo "Upstream Basalt \`$tip\`, $count commits not yet in Amperite's \`$base\`."
  echo
} > "$out/report.md"

# merge-tree needs no working tree: exit 1 lists what a real merge could not resolve
if conflicts=$(git merge-tree --write-tree --name-only "origin/$base" upstream/main); then
  echo clean > "$out/status"
  git checkout -q -B sync/upstream "origin/$base"
  git merge -q --no-ff --no-edit -m "merge: upstream basalt $tip ($count commits)" upstream/main
  {
    echo "The merge is clean. Amperite's own changes to Basalt files are listed in \`amperite/overrides.toml\`; those whose"
    echo "upstream copy changed need a look (\`python3 amperite/drift.py --diff\` shows what to port):"
    echo
    echo '```'
    python3 amperite/drift.py --upstream upstream/main || true
    echo '```'
  } >> "$out/report.md"
else
  echo conflict > "$out/status"
  files=$(printf '%s\n' "$conflicts" | grep '^CONFLICT' | sed -E 's/^CONFLICT \(([^)]*)\).*/\1/' | sort | uniq -c | sort -rn || true)
  {
    echo "The merge has conflicts, so no branch was pushed. Resolve them by hand: \`git merge upstream/main\` on a branch."
    echo
    echo "Conflicts by kind:"
    echo '```'
    echo "$files"
    echo '```'
    echo "Files:"
    echo '```'
    printf '%s\n' "$conflicts" | sed -n '2,$p' | grep -vE '^(CONFLICT|Auto-merging)' | sort -u | head -80
    echo '```'
  } >> "$out/report.md"
fi
