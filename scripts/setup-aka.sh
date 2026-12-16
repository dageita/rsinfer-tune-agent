#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
pin=e6e2926d5251c7b815597af165d6396c42e4001c
repo=${1:-/src/atrex-kernel-agent}
mkdir -p local-bench
dest="local-bench/aka-$pin"
if [[ ! -d "$dest" ]]; then
    staging=$(mktemp -d local-bench/aka-stage-XXXXXX)
    git -C "$repo" archive "$pin" src/aka LICENSE | tar -x -C "$staging"
    mv -T "$staging" "$dest"
fi
PYTHONPATH="$dest/src" python3 -c 'import aka, aka.light.tasks.api; print(aka.__version__, aka.__file__)'
