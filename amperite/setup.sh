#!/bin/sh
# One-time setup per clone: the upstream remote and the merge driver .gitattributes names.
set -e
git remote get-url upstream >/dev/null 2>&1 || git remote add upstream https://github.com/jesdga95/basalt
git config merge.ours.driver true
git config rerere.enabled true
git fetch upstream main
echo "ready: git merge upstream/main, then python3 amperite/drift.py"
