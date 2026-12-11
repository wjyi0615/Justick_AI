#!/usr/bin/env bash
# usage: data-branch.sh checkout BRANCH DIR | data-branch.sh save DIR MESSAGE
set -euo pipefail
case "$1" in
  checkout)
    if git fetch --depth=1 origin "$2"; then
      git worktree add "$3" FETCH_HEAD
      git -C "$3" switch -c "$2"
    else
      git worktree add --orphan -b "$2" "$3"
    fi ;;
  save)
    cd "$2"
    git add -A
    if ! git diff --cached --quiet; then
      git commit -m "$3"
      git push origin HEAD
    fi ;;
esac
