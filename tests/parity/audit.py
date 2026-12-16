"""Audit the generated BGR data, reference and predictions without rerunning inference."""
import hashlib
import json
import math
import sys
from pathlib import Path


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1]+1, row[j]+1, row[j-1]+(x != y)))
        row = cur
    return row[-1]


def audit(folder):
    manifest = (folder/"reference.json").read_bytes()
    refs = json.loads(manifest)
    if len(refs) != 1000:
        raise ValueError("expected 1000 samples")
    rows = []
    for start in range(0, 1000, 25):
        batch = json.loads((folder/f"batch-{start}.json").read_bytes())
        if len(batch) != 25:
            raise ValueError("incomplete batch")
        rows.extend(batch)
    worst = 0
    matches = 0
    for i, (row, ref) in enumerate(zip(rows, refs, strict=True)):
        image_hash = hashlib.sha256((folder/f"{i}.raw").read_bytes()).hexdigest()
        if row != {**ref, "native":row["native"]} or ref["id"] != i or ref["sha256"] != image_hash:
            raise ValueError(f"input identity mismatch at {i}")
        a, b = row["reference"], row["native"]
        if not all(math.isfinite(x[1]) for x in (a,b)):
            raise ValueError(f"nonfinite score at {i}")
        matches += a[0] == b[0]
        worst = max(worst, abs(a[1]-b[1]))
    chars = sum(len(r["rendered"]) for r in rows)
    report = dict(manifest_sha256=hashlib.sha256(manifest).hexdigest(), count=len(rows),
                  matches=matches, max_score_delta=worst, characters=chars)
    for name in ("reference","native"):
        edits = sum(distance(r["rendered"], r[name][0]) for r in rows)
        exact = sum(r["rendered"] == r[name][0] for r in rows)
        report[name] = dict(edits=edits, cer=edits/chars, exact=exact)
    print(json.dumps(report))
    (folder/"audit.json").write_text(json.dumps(report, indent=2)+"\n",encoding="utf8")
    if matches < 999 or worst > 1e-5 or report["native"]["cer"]-report["reference"]["cer"] > .001:
        raise SystemExit("parity failed")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
