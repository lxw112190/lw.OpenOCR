"""Generate local parity evidence from the reviewed, pinned upstream module."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/model"))
from verify import verify


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify()
    snapshot = ROOT / "models/OpenOCRv2"
    folder = snapshot / "rec_ctc"
    script = snapshot / "modeling_openocrv2_rec_ctc.py"
    if digest(script) != "46f60ad2ca0813c50cedc47466bf1d3f0e5aa27b16adf9f6c90b02e98e1af542":
        raise ValueError("Review updated Python module before executing")
    spec = importlib.util.spec_from_file_location("openocr_ctc", script)
    ref = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ref
    spec.loader.exec_module(ref)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = ref.OpenOCRv2RecConfig.from_dict(json.loads((folder / "config.json").read_bytes()))
    if cfg.characters != json.loads((folder / "characters.json").read_bytes()):
        raise ValueError("dictionary mismatch")
    model = ref.OpenOCRv2RecCTCModel(cfg).float().cpu().eval()
    model.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
    img = Image.open(args.sample).convert("RGB")
    if img.size != (500, 500):
        raise ValueError("Expected the 500x500 PP-OCR sample")
    boxes = [(20,31,310,76),(21,77,178,105),(22,205,240,230),
             (22,236,246,259),(22,267,184,293),(22,299,256,323)]
    crops = [np.array(img.crop(box))[:, :, ::-1].copy() for box in boxes]
    for width in (33, 65, 97, 129, 999, 65, 65):
        y, x = np.indices((33, width))
        crops.append(np.stack([x, y, x+y], axis=-1).astype(np.uint8))
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(snapshot=json.loads((ROOT / "model-lock.json").read_text()),
                    image_sha256=digest(args.sample), boxes=boxes, device="cpu", dtype="fp32",
                    threads=1, seed=0, logical_batch=32, micro_batch=8, batches=[], arrays={},
                    python=sys.version, torch=torch.__version__)
    def save(name, array):
        file = out / (name + ".npy")
        np.save(file, array, allow_pickle=False)
        manifest["arrays"][name] = dict(shape=array.shape, dtype=str(array.dtype), sha256=digest(file))
    for i, crop in enumerate(crops):
        save(f"bgr_{i}", crop)
    with torch.inference_mode():
        expected = model.recognize(crops, batch_size=32, micro_batch_size=8)
        single = model.recognize(crops, batch_size=32, micro_batch_size=1)
        for a, b in zip(expected, single):
            if a[0] != b[0] or not all(math.isfinite(x[1]) for x in (a,b)):
                raise ValueError((a,b))
        manifest.update(results=expected, micro1=single,
                        score_delta=max(abs(a[1]-b[1]) for a,b in zip(expected,single)))
        enc = model.model.encoder
        layers = dict(stem=enc.pope, local=enc.stages[0].blocks[0],
                      attention=enc.stages[1].blocks[2], head=enc.last_stage_layer,
                      logits=model.model.decoder.fc)
        layers.update({f"stage{i}": stage for i,stage in enumerate(enc.stages)})
        def hook(name):
            def capture(module, inputs, result):
                value = result[0] if isinstance(result, tuple) else result
                save(prefix + name, value.numpy())
            return capture
        for name, layer in layers.items():
            layer.register_forward_hook(hook(name))
        seen = []
        for group, (indices, batch) in enumerate(ref.recognition_batches(crops, cfg.preprocess_config, 32)):
            seen.extend(indices)
            prefix = f"group{group}_"
            manifest["batches"].append(dict(indices=indices, shape=batch.shape))
            save(prefix+"input", batch)
            values, ids = model(torch.from_numpy(batch)).max(-1)
            save(prefix+"ids", ids.numpy())
            save(prefix+"scores", values.numpy())
            texts, scores = ref.decode_ctc(ids.numpy(), values.numpy(), model.characters)
            for i, text, score in zip(indices, texts, scores):
                if (ref._clean(text, score), score) != expected[i]:
                    raise ValueError(f"Forward/recognize mismatch at {i}")
        if sorted(seen) != list(range(len(crops))):
            raise ValueError("Missing or duplicate batch slot")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
                                                  allow_nan=False), encoding="utf8")
    print(expected[:len(boxes)], manifest["score_delta"], len(manifest["arrays"]))


if __name__ == "__main__":
    run()
