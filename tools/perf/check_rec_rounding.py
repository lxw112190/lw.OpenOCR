"""Compare matching full OCR reports when only REC rounding may differ."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def compare(a, b, tolerance, thresholds=()):
    # Acceptance is inclusive. Rounding can change a decision even when
    # both scores are within the caller's absolute error budget.
    thresholds = tuple(thresholds)
    if any(not 0 <= threshold <= 1 for threshold in thresholds):
        raise ValueError("invalid acceptance threshold")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid tolerance")
    if a["config"] != b["config"] or a["config"]["mode"] != "full" or a["actual"] != b["actual"]:
        raise ValueError("need matching full OCR configurations and ISA")
    scores, ratios = [], []
    for old, new in zip(a["results"], b["results"], strict=True):
        name = old["input"][0]
        if old["input"] != new["input"] or len(old["items"]) != len(new["items"]):
            raise ValueError(f"{name}: input or region count mismatch")
        for i, (x, y) in enumerate(zip(old["items"], new["items"])):
            if x[:3] != y[:3] or x[4:] != y[4:]:
                raise ValueError(f"{name} region {i}: text, order, flags or detection changed")
            delta = abs(x[3] - y[3])
            if not (0 <= x[3] <= 1 and 0 <= y[3] <= 1 and delta <= tolerance):
                raise ValueError(f"{name} region {i}: REC score {x[3]} vs {y[3]}")
            for threshold in thresholds:
                if (x[3] >= threshold) != (y[3] >= threshold):
                    raise ValueError(f"{name} region {i}: crossed REC threshold {threshold}: "
                                     f"{x[3]} vs {y[3]}")
            scores.append(delta)
        ratios.append(old["p50"] / new["p50"])
    if not scores:
        raise ValueError("no recognized regions")
    return dict(pages=len(ratios), regions=len(scores), max_delta=max(scores),
                median_speedup=median(ratios), faster=sum(x > 1 for x in ratios))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--max-delta", type=float, required=True)
    parser.add_argument("--threshold", action="append", type=float, default=[],
                        help="reject changes in score >= threshold (repeatable)")
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.base.read_bytes()),
                             json.loads(args.candidate.read_bytes()), args.max_delta, args.threshold)))
