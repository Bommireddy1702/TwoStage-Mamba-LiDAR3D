"""Assemble G1G2_REPORT.md from the g1/g2 run folders (every number MEASURED or labelled)."""
import argparse
import json
from pathlib import Path


def _json(path):
    try:
        text = Path(path).read_text()
        start = text.find("{")
        return json.loads(text[start:]) if start >= 0 else None
    except (OSError, ValueError):
        return None


def build(g1, g2):
    lines = ["# G1 / G2 report", "", "Generated from logs; values are MEASURED on this machine unless labelled.", ""]
    for title, folder in (("G1", g1), ("G2", g2)):
        if folder is None:
            continue
        folder = Path(folder)
        lines += [f"## {title}: `{folder}`", "", "| Step | Status |", "|---|---|"]
        status = (folder / "status.txt").read_text().split("\n") if (folder / "status.txt").exists() else []
        lines += [f"| {s.split()[0]} | {s.split()[1]} |" for s in status if s.strip()]
        lines.append("")
        if title == "G1":
            hw = (folder / "hardware.log")
            if hw.exists():
                lines += ["### Hardware", "```", *hw.read_text().splitlines()[:12], "```", ""]
            est = _json(folder / "r0_estimate.log")
            if est:
                lines += ["### R0 time estimate (PLAUSIBLE, extrapolated)", "```json", json.dumps(est, indent=2), "```", ""]
        else:
            for name in ("two_stage_R3", "two_stage_R3_b16", "two_stage_R2", "two_stage_Cfeat", "neighbour_cap"):
                data = _json(folder / f"{name}.json")
                if not data:
                    continue
                if "losses" in data:
                    data = dict(data, losses=data["losses"][-3:], step_ms=data.get("step_ms", [])[-5:])
                lines += [f"### {name}", "```json", json.dumps(data, indent=2)[:4000], "```", ""]
            tests = folder / "gpu_tests.log"
            if tests.exists():
                lines += ["### tests/gpu (tail)", "```", *tests.read_text().splitlines()[-25:], "```", ""]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--g2", type=Path)
    parser.add_argument("--output", type=Path, default=Path("G1G2_REPORT.md"))
    args = parser.parse_args()
    args.output.write_text(build(args.g1, args.g2))
    print(args.output)


if __name__ == "__main__":
    main()
