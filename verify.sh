#!/usr/bin/env bash
set -euo pipefail

# Refuse optimized Python execution (asserts must remain active).
if [ "${PYTHONOPTIMIZE:-0}" != "0" ] && [ -n "${PYTHONOPTIMIZE:-}" ]; then
  echo "ERROR: PYTHONOPTIMIZE=${PYTHONOPTIMIZE} is forbidden" >&2
  exit 2
fi
for arg in "$@"; do
  if [ "$arg" = "-O" ] || [ "$arg" = "-OO" ]; then
    echo "ERROR: Python optimization flag $arg is forbidden" >&2
    exit 2
  fi
done

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FLINT_NUM_THREADS=1

ROOT="$(cd "$(dirname "$0")" && pwd)"
TMPBIN="$(mktemp -d)"
trap 'rm -rf "$TMPBIN"' EXIT

echo "=== [1/7] Verify -O and PYTHONOPTIMIZE=1 refusal (exit 2) ==="
set +e
python3 -B -O "$ROOT/scripts/prove_theorem_1.py" >/dev/null 2>&1
RC_O=$?
PYTHONOPTIMIZE=1 python3 -B "$ROOT/scripts/prove_theorem_1.py" >/dev/null 2>&1
RC_ENV=$?
set -e
if [ "$RC_O" -ne 2 ] || [ "$RC_ENV" -ne 2 ]; then
  echo "ERROR: expected exit 2 for -O ($RC_O) and PYTHONOPTIMIZE=1 ($RC_ENV)" >&2
  exit 1
fi
echo "OPT_REFUSAL=PASS (-O:$RC_O, PYTHONOPTIMIZE=1:$RC_ENV)"

echo "=== [2/7] Compile & selftest zero-warning ISO C++17 engines ==="
g++ -std=c++17 -O2 -Wall -Wextra -Werror "$ROOT/cpp/ed_hubbard_spin.cpp" -o "$TMPBIN/ed_hubbard_spin"
g++ -std=c++17 -O2 -Wall -Wextra -Werror "$ROOT/cpp/vmc_triangular.cpp" -o "$TMPBIN/vmc_triangular"
g++ -std=c++17 -O2 -Wall -Wextra -Werror "$ROOT/cpp/vmc_repair_j1j4.cpp" -o "$TMPBIN/vmc_repair_j1j4"
"$TMPBIN/ed_hubbard_spin" selftest
"$TMPBIN/vmc_triangular" selftest
"$TMPBIN/vmc_repair_j1j4" selftest

if [ "${1:-}" = "--recompute" ]; then
  echo "=== [2b/7] Full byte-identical C++17 ED + VMC recomputation ==="
  "$TMPBIN/ed_hubbard_spin" hubbard12 "$TMPBIN/ed_hubbard12.json"
  "$TMPBIN/ed_hubbard_spin" spin "$TMPBIN/ed_spin_models.json"
  "$TMPBIN/vmc_triangular" run "$TMPBIN/vmc_results.json"
  diff -u "$ROOT/data/ed_hubbard12.json" "$TMPBIN/ed_hubbard12.json"
  diff -u "$ROOT/data/ed_spin_models.json" "$TMPBIN/ed_spin_models.json"
  diff -u "$ROOT/data/vmc_results.json" "$TMPBIN/vmc_results.json"
  echo "RECOMPUTE_BYTE_IDENTICAL=PASS"
fi

echo "=== [3/7] Theorem 1 (Exact 4th-order Schrieffer-Wolff + 80-dps Arb) ==="
python3 -B "$ROOT/scripts/prove_theorem_1.py"

echo "=== [4/7] Theorem 2 (Triangular DOS, CSL Chern, Slave-Rotor, Arb EFT audit) ==="
python3 -B "$ROOT/scripts/prove_theorem_2.py"

echo "=== [5/7] Theorem 3, Theorem 4 & Theorem 5 repair (Independent ED + VMC cross-checks) ==="
python3 -B "$ROOT/scripts/prove_theorem_3.py"
python3 -B "$ROOT/scripts/prove_theorem_4.py"
python3 -B "$ROOT/scripts/prove_theorem_5_repair.py"

echo "=== [6/7] Dynamic literature audit + 36 adversarial tamper tests ==="
python3 -B "$ROOT/scripts/audit_literature.py"
python3 -B "$ROOT/scripts/tamper_tests.py"

echo "=== [7/7] Hygiene, leak scan, PYC count, and SHA-256 manifest ==="
python3 -B "$ROOT/scripts/check_hygiene.py"
echo "VERIFY_ALL=PASS"
