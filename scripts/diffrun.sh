#!/bin/bash
# Differential check: run the same guest twice and find where the two runs
# first disagree about architectural state.
#
# The emulator is deterministic, so any change that is meant to be transparent
# — a JIT, a cache, a rewritten fast path — must produce an identical state
# trace. Where it does not, the first differing fingerprint brackets the bug to
# one sampling interval, with the reference run's answer to hand.
#
#   scripts/diffrun.sh <interval> <reference-env> <candidate-env> -- <args...>
#
# e.g. prove the JIT matches the interpreter over an ISO boot:
#   scripts/diffrun.sh 1000000 BEEMU_NOJIT=1 BEEMU_JIT=1 -- scratchpad/alpine.iso
set -u

interval="${1:?usage: diffrun.sh <interval> <ref-env> <cand-env> -- <args...>}"
ref_env="${2:?}"
cand_env="${3:?}"
shift 3
[ "${1:-}" = "--" ] && shift

BIN="${BEEMU_BIN:-./target/release/beemu}"
OUT="${TMPDIR:-/tmp}/beemu-diffrun.$$"
mkdir -p "$OUT"

run() {
  local label="$1" extra="$2"
  # Drop them before "$@" is handed to the emulator: leaving them in passed
  # "ref" as the disk image, so both runs failed to start and the comparison
  # of two empty traces reported IDENTICAL.
  shift 2
  # shellcheck disable=SC2086
  env BEEMU_HEADLESS=1 BEEMU_STATEHASH="$interval" $extra "$BIN" "$@" \
    > "$OUT/$label.out" 2> "$OUT/$label.err" &
  local pid=$!
  wait $pid
  grep -a '^STATEHASH ' "$OUT/$label.err" > "$OUT/$label.hash"
}

shift_args=("$@")
run ref "$ref_env" "${shift_args[@]}"
run cand "$cand_env" "${shift_args[@]}"

ref_n=$(wc -l < "$OUT/ref.hash")
cand_n=$(wc -l < "$OUT/cand.hash")
echo "reference: $ref_n samples   candidate: $cand_n samples"

# A run that never sampled proves nothing. Two empty traces are equal, and
# reporting that as agreement is how a broken harness passes silently.
if [ "$ref_n" -eq 0 ] || [ "$cand_n" -eq 0 ]; then
  echo "NO SAMPLES: a run produced no fingerprints — the check did not happen"
  tail -3 "$OUT/ref.err" "$OUT/cand.err" 2>/dev/null
  exit 1
fi

if diff -q "$OUT/ref.hash" "$OUT/cand.hash" >/dev/null 2>&1; then
  echo "IDENTICAL: the two runs agree at every sample"
  rm -rf "$OUT"
  exit 0
fi

# First differing line, and a little context either side.
line=$(diff --unchanged-line-format= --old-line-format='%dn ' --new-line-format= \
        "$OUT/ref.hash" "$OUT/cand.hash" 2>/dev/null | awk '{print $1; exit}')
if [ -z "$line" ]; then
  echo "DIVERGED: traces differ in length only (one run stopped early)"
  echo "  reference tail:"; tail -2 "$OUT/ref.hash"
  echo "  candidate tail:"; tail -2 "$OUT/cand.hash"
  echo "artifacts in $OUT"
  exit 1
fi

echo "DIVERGED at sample $line — the guest state differs within $interval instructions"
echo "  reference:  $(sed -n "${line}p" "$OUT/ref.hash")"
echo "  candidate:  $(sed -n "${line}p" "$OUT/cand.hash")"
prev=$((line - 1))
[ "$prev" -ge 1 ] && echo "  last agreed: $(sed -n "${prev}p" "$OUT/ref.hash")"
echo "artifacts in $OUT"
exit 1
