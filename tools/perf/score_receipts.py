"""Evaluate full CTC reports against SROIE quadrilaterals. Requires scipy and shapely>=2."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely import Polygon, STRtree, make_valid


def polygon(coords):
    geom = make_valid(Polygon(np.asarray(coords).reshape(-1, 2)))
    if not np.isfinite(geom.area) or geom.area <= 0:
        raise ValueError("degenerate polygon")
    return geom


def align(truth, predictions):
    # First maximize cardinality at IoU >= .5, then maximize total overlap.
    tree = STRtree(predictions)
    scores = np.zeros((len(truth), len(predictions)))
    for i, ref in enumerate(truth):
        for j in tree.query(ref):
            pred = predictions[j]
            intersection = ref.intersection(pred).area
            scores[i, j] = intersection / (ref.area + pred.area - intersection)
    gain = np.where(scores >= .5, 1 + min(scores.shape) + scores, 0)
    rows, cols = linear_sum_assignment(gain, maximize=True)
    return {int(i): (int(j), scores[i, j]) for i, j in zip(rows, cols) if gain[i, j]}


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
    return row[-1]


def evaluate(report, folder):
    pairs, overlap, matched = [], [], {}
    count = detections = 0
    for page in report["results"]:
        name, _, _, digest = page["input"]
        src = folder / name
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f"wrong input: {src}")
        lines = src.with_suffix(".csv").read_text(encoding="utf-8-sig").splitlines()
        refs = [line.split(",", 8) for line in lines]
        regions = [polygon(list(map(float, ref[:8]))) for ref in refs]
        items = page["items"]
        matches = align(regions, [polygon(v[5]) for v in items])
        used = set()
        count += len(refs)
        detections += len(items)
        for i, ref in enumerate(refs):
            text = ref[8]
            if i in matches:
                j, iou = matches[i]
                used.add(j)
                overlap.append(iou)
                matched[name, i] = items[j]
                pairs.append((text, items[j][2], True))
            else:
                pairs.append((text, "", False))
        pairs.extend(("", row[2], False) for j, row in enumerate(items) if j not in used)
    result = dict(pages=len(report["results"]), references=count, detected=detections,
                  matches=len(overlap), matched_iou=mean(overlap) if overlap else None,
                  iou_per_reference=sum(overlap)/count)
    for key, norm in [("raw", str), ("casefold", str.casefold)]:
        data = [(norm(x), norm(y), hit) for x, y, hit in pairs]
        edits = sum(distance(a, b) for a, b, _ in data)
        chars = sum(len(a) for a, _, _ in data)
        exact = sum(hit and a == b for a, b, hit in data)
        result[key] = dict(edits=edits, chars=chars, cer=edits/chars,
                           exact=exact, line_rate=exact/count)
    return result, matched


def compare(base, candidate, folder):
    inputs = [r["input"] for r in base["results"]]
    if (not inputs or len(set(x[0] for x in inputs)) != len(inputs)
            or inputs != [r["input"] for r in candidate["results"]]
            or base["config"] != candidate["config"] or base["config"]["mode"] != "full"):
        raise ValueError("need identical full-page configurations and unique inputs")
    old, a = evaluate(base, folder)
    new, b = evaluate(candidate, folder)
    keys = a.keys() & b.keys()
    changes = dict(common=len(keys), lost=len(a)-len(keys), gained=len(b)-len(keys),
                   text_changes=sum(a[k][2] != b[k][2] for k in keys))
    for field, idx in [("rec", 3), ("det", 4)]:
        d = [abs(a[k][idx] - b[k][idx]) for k in keys]
        changes[field] = dict(mean_abs=mean(d), max_abs=max(d)) if d else None
    # Include predictions outside annotated boxes. Their text still affects CER.
    aligned = []
    for ref, pred in zip(base["results"], candidate["results"]):
        left, right = ref["items"], pred["items"]
        links = align([polygon(v[5]) for v in left], [polygon(v[5]) for v in right])
        for i, (j, iou) in links.items():
            aligned.append((iou, abs(left[i][3]-right[j][3]), left[i][2] != right[j][2]))
    cross = dict(matched=len(aligned), removed=old["detected"]-len(aligned),
                 added=new["detected"]-len(aligned))
    if aligned:
        ious, scores, texts = zip(*aligned)
        cross.update(mean_iou=mean(ious), min_iou=min(ious), max_rec_delta=max(scores),
                     text_changes=sum(texts))
    return dict(base=old, candidate=new, changes=changes, predictions=cross)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("base", "candidate", "folder"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.base.read_bytes()), json.loads(args.candidate.read_bytes()),
                             args.folder), indent=2, allow_nan=False))
