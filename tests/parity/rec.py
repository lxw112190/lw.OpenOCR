"""Compare native layers or batched ABI results against the M1 reference, never update goldens."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

root = Path(__file__).resolve().parents[2]
ref = root / "build/ref1"
manifest = json.loads((root / "reference/pytorch/golden.json").read_bytes())


def load(name):
    path = ref / (name + ".npy")
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["arrays"][name]["sha256"]:
        raise ValueError("fixture mismatch: " + name)
    return np.load(path, allow_pickle=False)


with tempfile.TemporaryDirectory() as temp:
    folder = Path(temp)
    lines = []
    for i in range(len(manifest["results"])):
        crop = load(f"bgr_{i}")
        crop.tofile(folder / f"{i}.raw")
        lines.append(f"{crop.shape[0]} {crop.shape[1]}")
    order = subprocess.check_output([Path(sys.argv[1]).resolve(), root / "models/OpenOCRv2"],
                                    cwd=temp, encoding="utf8", input="\n".join(lines), text=True).splitlines()
    if sys.argv[2:] == ["--batch"]:
        results = json.loads("\n".join(order))
        for i, ((text, score), (gold, expected_score)) in enumerate(zip(results, manifest["results"], strict=True)):
            if text != gold or not np.isfinite(score) or abs(score - expected_score) > 1e-5:
                raise ValueError((i, text, gold, score, expected_score))
        print(len(results), "C ABI items match in input order")
        sys.exit(0)
    expected = []
    stats = {}
    for g, group in enumerate(manifest["batches"]):
        _, _, h, w = group["shape"]
        inputs = load(f"group{g}_input")
        names = "stem local stage0 attention stage1 stage2 head logits".split()
        layers = {k: load(f"group{g}_{k}") for k in names}
        ids = load(f"group{g}_ids")
        for slot, i in enumerate(group["indices"]):
            text, score = json.loads((folder / f"{i}.json").read_bytes())
            actual, ref_score = manifest["results"][i]
            if text != actual or not np.isfinite(score) or abs(score-ref_score)>1e-5:
                raise ValueError((i,text,actual,score,ref_score))
            expected.append(f"{i} {h} {w}")
            for layer, target in [("input", inputs[slot])] + [(k,v[slot]) for k,v in layers.items()]:
                x = np.fromfile(folder / f"{i}.{layer}", np.float32).reshape(target.shape)
                if layer == "input":
                    np.testing.assert_array_equal(x, target)
                else:
                    if not np.isfinite(x).all():
                        raise ValueError(layer)
                    if layer == "logits":
                        np.testing.assert_array_equal(x.argmax(-1), ids[slot])
                    diff = np.abs(x-target)
                    peak, scale, rms = stats.get(layer, (0,0,0))
                    stats[layer] = (max(peak,float(diff.max())),max(scale,float(np.abs(target).max())),
                                    max(rms,float(np.linalg.norm(diff)/np.linalg.norm(target))))
    for layer, (peak, _, error) in stats.items():
        bound = {"stem":1e-5, "local":2e-5, "stage0":5e-5, "attention":5e-5,
                 "stage1":5e-5, "stage2":5e-4, "head":5e-4, "logits":1e-3}[layer]
        if peak > bound or error > 1e-5:
            raise ValueError((layer, peak, error))
    if expected != order:
        raise ValueError((expected, order))
    print(len(order), "exact inputs, slots and IDs", stats)
