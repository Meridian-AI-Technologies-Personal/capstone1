#!/usr/bin/env bash
# Publish a failed step's error (from err.txt) as annotations on the run page, so the reason can be read
# from the run summary or GitHub's API without opening the full log. Usage: report_failure.sh "<step>"
step="${1:-step}"
[ -s err.txt ] || { echo "::error title=$step failed::no error text captured"; exit 0; }
# The inner reasons from the nested deployments (inner.txt) come first: they name the real cause.
text=$( { [ -s inner.txt ] && cat inner.txt; grep -v '^WARNING' err.txt; } | tr -s '[:space:]' ' ')
[ -n "$text" ] || text=$(tr -s '[:space:]' ' ' < err.txt)
# Annotations are short, so split a long Azure error into a few parts.
for i in 0 1 2 3; do
  part="${text:$((i * 900)):900}"
  [ -n "$part" ] || break
  echo "::error title=$step failed (part $((i + 1)))::$part"
done
