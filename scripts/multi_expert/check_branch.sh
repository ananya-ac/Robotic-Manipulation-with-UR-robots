#!/bin/bash
# The multi_expert_dagger branch may differ from main only in scripts/ and README.md (the codebase
# is shared). Fails, listing the offending paths, if committed or uncommitted changes touch
# anything else. Run before every commit:  bash scripts/multi_expert/check_branch.sh
cd "$(git rev-parse --show-toplevel)" || exit 1
BASE=${BASE:-main}
bad=$( { git diff --name-only "$BASE"...HEAD; git diff --name-only HEAD; git ls-files --others --exclude-standard; } \
       | sort -u | grep -v -E '^(scripts/|README\.md$)' )
if [ -n "$bad" ]; then
    echo "check_branch: these paths differ from $BASE outside scripts/ and README.md:" >&2
    echo "$bad" | sed 's/^/  /' >&2
    exit 1
fi
echo "check_branch: OK (only scripts/ and README.md differ from $BASE)"
