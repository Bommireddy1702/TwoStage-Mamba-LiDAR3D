"""Builds a static copy of the site (no Python server needed) into dist_static/.

The detection results for the bundled test cases are taken from the running local server
(run_local.sh) once, with every model and a low score floor; the page filters them by the
chosen models and score threshold. Usage:  python tools/build_static.py [http://127.0.0.1:8765]
"""
import json
import re
import shutil
import sys
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist_static"
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"
MODELS = "R0,R2,R3,R2s,R3s"


def get(path):
    with urllib.request.urlopen(BASE + path) as r:
        return json.loads(r.read())


def post_detect(case_dir: Path, frame: str):
    boundary = uuid.uuid4().hex
    parts = []
    for field, sub, ext in (("lidar", "velodyne", ".bin"), ("image", "image_2", ".png"), ("calib", "calib", ".txt"), ("label", "label_2", ".txt")):
        p = case_dir / sub / f"{frame}{ext}"
        if p.is_file():
            parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{p.name}"\r\n'
                          "Content-Type: application/octet-stream\r\n\r\n").encode() + p.read_bytes() + b"\r\n")
    for k, v in (("models", MODELS), ("score_threshold", "0.05")):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(BASE + "/api/detect", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "data" / "cases").mkdir(parents=True)
    shutil.copy(ROOT / "frontend" / "styles.css", OUT / "styles.css")
    shutil.copytree(ROOT / "frontend" / "js", OUT / "js")

    # index: page content only (the host adds doctype/html/head/body), flagged as the static build
    html = (ROOT / "frontend" / "index.html").read_text()
    head = re.search(r"<head>(.*?)</head>", html, re.S).group(1)
    body = re.search(r"<body>(.*?)</body>", html, re.S).group(1)
    head = re.sub(r'<meta (charset|name="viewport")[^>]*>\s*', "", head)
    head = head.replace("<title>LION + M1+ — a second look at every box</title>", "<title>LiDAR 3D Detection IITI</title>")
    body = body.replace('<script type="module" src="js/main.js"></script>',
                        '<script>window.LMP_STATIC = true;</script>\n<script type="module" src="js/main.js"></script>')
    (OUT / "index.html").write_text(head.strip() + "\n" + body.strip() + "\n")

    status = get("/api/status")
    status["engine"] = "static"
    (OUT / "data" / "status.json").write_text(json.dumps(status))
    shutil.copy(ROOT / "data" / "results.json", OUT / "data" / "results.json")

    samples = get("/api/samples")
    for s in samples:
        case_dir = ROOT / "samples" / s["case"]
        d = post_detect(case_dir, s["frame"])
        assert not d["errors"], d["errors"]
        (OUT / "data" / "cases" / f"{s['frame']}.json").write_text(json.dumps(d, separators=(",", ":")))
        img = s["files"].get("image")
        if img:
            (OUT / "samples" / s["case"] / Path(img).parent).mkdir(parents=True, exist_ok=True)
            shutil.copy(case_dir / img, OUT / "samples" / s["case"] / img)
        s["files"] = {k: v for k, v in s["files"].items() if k == "image"}
        s["meta"] = {"description": s["meta"].get("description", "")}
        print(s["case"], s["frame"], {m: len(v) for m, v in d["detections"].items()})
    (OUT / "data" / "samples.json").write_text(json.dumps(samples))
    files = sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file())
    print(len(files), "files,", round(sum((OUT / f).stat().st_size for f in files) / 2**20, 1), "MB")


if __name__ == "__main__":
    main()
