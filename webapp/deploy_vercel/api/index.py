"""Vercel entry point: the FastAPI app serves /api/*; the CDN serves public/ (site + sample frames).

vercel.json rewrites /api/<route> to /api/index?__route=<route>; the wrapper below restores the
original path before FastAPI routes the request."""
import os
import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LMP_ENGINE", "precomputed")
os.environ.setdefault("LMP_PRECOMPUTED_DIR", str(ROOT / "precomputed"))
os.environ.setdefault("LMP_RESULTS_JSON", str(ROOT / "data" / "results.json"))
os.environ.setdefault("LMP_SAMPLES_DIR", str(ROOT / "public" / "samples"))
os.environ.setdefault("LMP_MAX_POINTS_SENT", "60000")   # keeps responses well under Vercel's 4.5 MB limit

from backend.app import app as fastapi_app  # noqa: E402


async def app(scope, receive, send):
    if scope["type"] == "http":
        query = parse_qsl(scope.get("query_string", b"").decode(), keep_blank_values=True)
        route = next((v for k, v in query if k == "__route"), None)
        if route is not None:
            rest = [(k, v) for k, v in query if k != "__route"]
            path = "/api/" + route.lstrip("/")
            scope = dict(scope, path=path, raw_path=path.encode(), query_string=urlencode(rest).encode())
    await fastapi_app(scope, receive, send)
