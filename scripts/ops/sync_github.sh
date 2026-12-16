#!/usr/bin/env bash
# The public repository contains neither the feedback sets nor the private evaluation data.
# Those go to FrontierAM_databack. Filter every commit in a disposable local clone and only fast-forward
# the public branch. Use the GitHub CLI credential helper; never put credentials in a remote URL.
# Excluded everywhere in history: */tests/private/*, */data/private/*, */data/public/*, */cases/private/*, */docker_eval/private_pilot/*,
# and the private seed and manifest files of exponential v2.
# Usage: scripts/ops/sync_github.sh [refspec ...]   (default: protocol-2h:main, the only branch on GitHub)
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD
PROJECT=IceySakura/FrontierAM
REMOTE="https://github.com/$PROJECT.git"
BRANCHES=("$@")
[ $# -eq 0 ] && BRANCHES=(protocol-2h:main)
gh api "repos/$PROJECT" --jq 'select(.permissions.push) | .full_name' | rg -qx "$PROJECT"
mkdir -p "$REPO/var/dist"
work=$(mktemp -d "$REPO/var/dist/github.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
git -c pack.threads=1 clone -q --no-local --bare "$REPO" "$work/mirror.git"
cd "$work/mirror.git"
git config pack.threads 1
"$REPO/.venv-ops/bin/git-filter-repo" --force --quiet --invert-paths \
    --path-glob '*/tests/private/*' --path-glob '*/data/private/*' --path-glob '*/data/public/*' --path-glob '*/cases/private/*' \
    --path-glob '*/docker_eval/private_pilot/*' --path-glob '*private_seeds.json' \
    --path-glob '*synthetic_private_manifest.json' --path-glob '*suitesparse_private_provenance.json'
left=$(git log --all --name-only --format= | rg -m 5 '/tests/private/|/data/private/|/data/public/|/cases/private/|private_pilot/|private_seeds\.json|private_manifest|private_provenance' || true)
[ -z "$left" ] || { echo "private paths still present: $left" >&2; exit 1; }
git -c credential.helper= -c credential.helper='!gh auth git-credential' -c http.version=HTTP/1.1 \
    push "$REMOTE" "${BRANCHES[@]}"
for ref in "${BRANCHES[@]}"; do
    target=${ref##*:}
    gh api "repos/$PROJECT/commits/${target#refs/heads/}" --jq '.sha'
done
