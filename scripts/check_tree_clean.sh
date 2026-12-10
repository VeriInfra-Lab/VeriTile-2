#!/usr/bin/env bash
# The gate's tree check (#1456): fails when the checkout differs from its commit, that is when a gate
# step changed, added or deleted a file that Git does not ignore. The gate runs it after its class-A
# pool, after the source-writing test_fork_targets.py and after its class-B pool.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2
changed=$(git status --porcelain) || exit 2
[ -z "$changed" ] && exit 0
echo "the working tree differs from HEAD:"
echo "$changed"
exit 1
