#!/usr/bin/env bash
# Runs tests/memory.rs under Valgrind, which fails on leaked memory and on invalid memory
# access. Run it through scripts/test-linux-docker.sh --memory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

program="$(cargo test --locked --test memory --no-run --message-format=json |
  sed -n 's/.*"executable":"\([^"]*\)".*/\1/p')"
[ -x "$program" ] || { echo "couldn't build the test program" >&2; exit 1; }

TENUIS_VALGRIND=1 valgrind --leak-check=full --show-leak-kinds=definite,indirect \
  --errors-for-leak-kinds=definite,indirect --num-callers=30 --error-exitcode=9 \
  --suppressions=scripts/linux/valgrind.supp \
  "$program" --ignored --test-threads=1
