#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: ./sync to github.sh git@github.com:USER/REPO.git"
  echo "   or: ./sync to github.sh https://github.com/USER/REPO.git"
  exit 1
fi

REMOTE_URL="$1"

if [ ! -d .git ]; then
  git init
fi

git add .
git commit -m "Initial public release of UAV autonomy research suite" || true

if git remote get-url origin >/dev/null 2>&1; then
  git remote set-url origin "$REMOTE_URL"
else
  git remote add origin "$REMOTE_URL"
fi

git branch -M main
git push -u origin main
