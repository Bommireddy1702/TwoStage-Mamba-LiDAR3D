#!/bin/bash
# Start the site with the real stored predictions: http://127.0.0.1:8765
cd "$(dirname "$0")" && LMP_ENGINE=precomputed exec .venv/bin/uvicorn backend.app:app --host 127.0.0.1 --port 8765
