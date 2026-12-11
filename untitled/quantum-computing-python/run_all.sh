#!/bin/zsh
# Run every program and report a pass/fail summary.
cd "$(dirname "$0")"
pass=0; fail=0; failed=()
for f in $(find . -name '*.py' | sort); do
  if timeout 120 python3 -I "$f" >/dev/null 2>&1; then
    pass=$((pass+1)); print -- "  ok   $f"
  else
    fail=$((fail+1)); failed+=("$f"); print -- "  FAIL $f"
  fi
done
print -- "\npassed: $pass   failed: $fail"
(( fail )) && { print -- "failing files:"; printf '  %s\n' "${failed[@]}"; exit 1 }
exit 0
