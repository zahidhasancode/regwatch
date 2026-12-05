#!/usr/bin/env bash
# Build the crawler Lambda package.
#
#   ./scripts/build_lambda.sh            # -> infra/build/crawler.zip
#
# Only the crawl path is packaged: it imports httpx and the stdlib, nothing
# else. boto3 is already in the Lambda runtime, so it is deliberately excluded
# rather than shipped again. langgraph, mcp, fastapi and pydantic are not
# needed to fetch documents and would multiply the package size for nothing.
#
# Built for linux/arm64 to match the function's Graviton architecture, which is
# both cheaper and faster per invocation than x86.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/infra/build"
STAGE="$BUILD/crawler"
ZIP="$BUILD/crawler.zip"

rm -rf "$STAGE" "$ZIP"
mkdir -p "$STAGE"

echo "Installing dependencies for linux/arm64..."
"$ROOT/.venv/bin/python" -m pip install \
  --quiet \
  --target "$STAGE" \
  --platform manylinux2014_aarch64 \
  --implementation cp \
  --python-version 3.13 \
  --only-binary=:all: \
  --upgrade \
  httpx >/dev/null

echo "Adding the regwatch source..."
cp -R "$ROOT/src/regwatch" "$STAGE/regwatch"

# Strip what never runs in Lambda: tests, caches, and the modules that need the
# heavy dependencies we deliberately did not install.
find "$STAGE" -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -type d -name "*.dist-info" -prune -exec rm -rf {} + 2>/dev/null || true
rm -rf "$STAGE/regwatch/mcp" "$STAGE/regwatch/agent" "$STAGE/regwatch/evals" "$STAGE/regwatch/api" \
  "$STAGE/regwatch/smoke.py"

echo "Zipping..."
(cd "$STAGE" && zip -qr "$ZIP" . -x '*.pyc')

SIZE=$(du -h "$ZIP" | cut -f1)
echo "Built $ZIP ($SIZE)"

# A package that cannot import is a deploy that fails at the first invocation,
# so check the entry point resolves before shipping it.
python3 - "$STAGE" <<'PY'
import sys, pathlib
stage = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(stage))
import regwatch.lambdas.crawler as c
assert callable(c.handler), "handler is not callable"
print("Import check passed: regwatch.lambdas.crawler.handler")
PY
