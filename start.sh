#!/usr/bin/env bash
# 1-command start: runs the notebook's loading and submission code on 40 drawn images.
# Needs uv (https://docs.astral.sh/uv/), which fetches Python and the pinned packages itself.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
exec uv run --no-project --python 3.12 --with numpy==2.2.6 --with pandas==2.2.3 --with opencv-python-headless==4.12.0.88 python demo.py
