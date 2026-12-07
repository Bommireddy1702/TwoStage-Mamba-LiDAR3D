"""Export training-loss curves (incl. stage-2 rcnn losses, debate A7) from upstream TensorBoard logs.

OpenPCDet writes scalars to <run>/output/<tag>/default/tensorboard. Training data only; these
curves diagnose an under-trained new head, they are not a generalisation measure.
"""
import argparse
import csv
from pathlib import Path


def export(log_dir, output, pattern="loss"):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    accumulator = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = [t for t in accumulator.Tags().get("scalars", []) if pattern in t or t.startswith("meta_data/learning_rate")]
    if not tags:
        raise ValueError(f"No scalar tags matching '{pattern}' in {log_dir}")
    with Path(output).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tag", "step", "value"])
        for tag in sorted(tags):
            for event in accumulator.Scalars(tag):
                writer.writerow([tag, event.step, event.value])
    return tags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print("\n".join(export(args.log_dir, args.output)))


if __name__ == "__main__":
    main()
