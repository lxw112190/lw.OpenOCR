"""Measure production CPU FP32 through the C ABI, in isolated processes."""
import argparse
import ctypes as c
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/parity"))
from vulkan import Config, Image, Item, Timing, p, u, i

MODES = {"ctc": 1, "det": 2, "full": 3, "ar": 4, "full-ar": 5}
ISA = ["auto", "scalar", "avx2", "reserved", "sse2"]


def memory():
    if sys.platform != "win32":
        return None, None
    class Counters(c.Structure):
        _fields_ = [("size", u), ("faults", u), ("peak_ws", c.c_size_t),
                    ("other", c.c_size_t * 7), ("private", c.c_size_t)]
    data = Counters(c.sizeof(Counters))
    query = c.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [p, p, u]
    if not query(p(-1), c.byref(data), data.size):
        raise c.WinError()
    return data.peak_ws, data.private


def measure(args, dll, isa, channel=None):
    lib = c.CDLL(str(dll.resolve()))
    def bind(name, *types, result=i):
        fn = getattr(lib, "lwocr_" + name)
        fn.argtypes, fn.restype = types, result
        return fn
    error = bind("last_error", result=c.c_char_p)
    def check(code):
        if code:
            raise RuntimeError(code, error().decode(errors="replace"))
    batch = bind("recognize_batch", p, p, u, p)
    count = bind("result_count", p, result=u)
    get = bind("result_get", p, u, p)
    timing = bind("result_timing", p, p)
    free = bind("result_free", p, result=None)
    cfg, ctx = Config(), p()
    check(bind("config_init", p, u)(c.byref(cfg), c.sizeof(cfg)))
    cfg.path = str(args.model.resolve()).encode()
    cfg.mode, cfg.isa, cfg.threads = MODES[args.mode], ISA.index(isa), args.threads
    images, inputs = [], []
    for source in args.inputs:
        buf = source.read_bytes()
        magic, width, height, limit, rgb = parse_ppm(buf)
        width, height = int(width), int(height)
        if magic != b"P6" or limit != b"255" or len(rgb) != 3*width*height:
            raise ValueError(source)
        img = Image(c.sizeof(Image), width, height, 3*width, 2, rgb, len(rgb))
        images.append((Image * args.batch)(*([img] * args.batch)))
        inputs.append([source.name, width, height, sha256(buf).hexdigest()])
    hashes = {f.relative_to(args.model).as_posix(): sha256(f.read_bytes()).hexdigest()
              for f in sorted(args.model.glob("*/*")) if f.suffix in (".json", ".safetensors")}
    def run(img):
        out = p()
        start = perf_counter()
        check(batch(ctx, img, args.batch, c.byref(out)))
        ms = (perf_counter()-start)*1000
        try:
            t = Timing(c.sizeof(Timing))
            check(timing(out, c.byref(t)))
            items = []
            for j in range(count(out)):
                v = Item(c.sizeof(Item))
                check(get(out, j, c.byref(v)))
                items.append([v.index, v.flags, (v.text or b"").decode(), v.score, v.det,
                              v.polygon[:2*v.n] if v.n else [], v.quad[:8] if v.quad else []])
            if cfg.mode in (1, 4) and len(items) != args.batch:
                raise ValueError("missing REC item")
            return {"ms": ms, "stages_ms": list(t.times)}, items
        finally:
            free(out)
    start = perf_counter()
    check(bind("create", p, p)(c.byref(cfg), c.byref(ctx)))
    load = (perf_counter()-start)*1000
    try:
        actual = None
        if hasattr(lib, "lwocr_get_cpu_isa"):
            value = i()
            check(bind("get_cpu_isa", p, p)(ctx, c.byref(value)))
            actual = ISA[value.value]
            if actual == "auto" or (isa != "auto" and actual != isa):
                raise ValueError("wrong ISA")
        if channel is not None:
            channel.send("ready")
            channel.recv()
        cold, first = run(images[0])
        if channel is not None:
            channel.send("cold")
        results = []
        for idx, img in enumerate(images):
            if channel is not None:
                channel.recv()
            runs = []
            expected = first if idx == 0 else None
            for _ in range(args.warmup + args.iterations):
                sample, items = run(img)
                if expected is not None and items != expected:
                    raise ValueError(("nondeterministic", inputs[idx]))
                expected = items
                runs.append(sample)
            hot = [r["ms"] for r in runs[args.warmup:]]
            mean = statistics.mean(hot)
            results.append(dict(input=inputs[idx], items=expected, raw=runs,
                                p50=statistics.median(hot), p95=sorted(hot)[math.ceil(.95*len(hot))-1],
                                mean=mean, minimum=min(hot), maximum=max(hot),
                                images_s=1000*args.batch/mean,
                                chars_s=1000*sum(len(v[2]) for v in expected)/mean))
            if channel is not None:
                channel.send(idx)
        if channel is not None:
            channel.recv()
        peak, private = memory()
        return dict(config=dict(mode=args.mode, backend="cpu", precision="fp32", threads=args.threads,
                                batch=args.batch, logical=cfg.batch, micro_requested=cfg.micro,
                                warmup=args.warmup, iterations=args.iterations, models=hashes,
                                platform=platform.platform(), cpu=platform.processor()),
                    load_ms=load, cold=cold, peak_ws=peak, private_bytes=private,
                    requested=isa, actual=actual, dll_sha256=sha256(dll.read_bytes()).hexdigest(),
                    results=results)
    finally:
        bind("destroy", p, result=None)(ctx)


def parse_ppm(buf):
    # Consume only the header separator. The first RGB byte can itself be whitespace.
    import re
    match = re.match(rb"(P6)\s+(\d+)\s+(\d+)\s+(255)(?:\r\n|\s)", buf)
    if not match:
        raise ValueError("expected binary PPM without comments")
    return (*match.groups(), buf[match.end():])


def paired_child(args, name, path, channel):
    with channel:
        isa = args.base_isa if name == "base" else args.isa
        report = measure(args, getattr(args, name), isa, channel)
        path.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


def interleave(args, names, round_id):
    """Keep both engines loaded. Never overlap timed calls or JSON serialization."""
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    workers = {}
    try:
        for name in names:
            path = args.output / f"{round_id}-{name}.json"
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=paired_child, args=(args, name, path, child))
            proc.start()
            child.close()
            workers[name] = proc, parent
            if parent.recv() != "ready":
                raise RuntimeError(f"{name} failed to initialize")
        for step in ["cold", *range(len(args.inputs))]:
            order = names if step == "cold" or step % 2 == 0 else names[::-1]
            for name in order:
                channel = workers[name][1]
                channel.send(step)
                if channel.recv() != step:
                    raise RuntimeError(f"{name} out of sync at {step}")
        for proc, channel in workers.values():
            channel.send("finish")
            proc.join()
            if proc.exitcode:
                raise RuntimeError(f"benchmark child exited {proc.exitcode}")
    finally:
        for proc, channel in workers.values():
            channel.close()
            if proc.is_alive():
                proc.terminate()
            proc.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--model", type=Path, default=ROOT / "models/OpenOCRv2")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--mode", choices=MODES, default="ctc")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--isa", choices=ISA[:3], default="auto")
    ap.add_argument("--base-isa", choices=ISA[:3], default="auto")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--interleave", action="store_true",
                    help="alternate engines per input with two resident child processes")
    ap.add_argument("--child", choices=["base", "candidate"])
    ap.add_argument("--diagnose-rounding", action="store_true",
                    help="experimental only: require exact repeats per DLL, record cross-DLL differences")
    args = ap.parse_args()
    if min(args.rounds, args.iterations, args.batch) < 1 or args.warmup < 0:
        ap.error("invalid sample count")
    if args.child:
        report = measure(args, getattr(args, args.child), args.base_isa if args.child=="base" else args.isa)
        print(json.dumps(report, allow_nan=False))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    reference, hashes, rows, outputs, differences = None, {}, [], {}, []
    for n in range(args.rounds):
        pair = {}
        names = ["base", "candidate"] if n%2 == 0 else ["candidate", "base"]
        if args.interleave:
            interleave(args, names, n)
        for name in names:
            path = args.output / f"{n}-{name}.json"
            if not args.interleave:
                with path.open("wb") as out:
                    subprocess.run([sys.executable, *sys.argv, "--child", name], stdout=out, check=True)
            report = pair[name] = json.loads(path.read_bytes())
            if hashes.setdefault(name, report["dll_sha256"]) != report["dll_sha256"]:
                raise ValueError("DLL changed")
            items = [v["items"] for v in report["results"]]
            if outputs.setdefault(name, items) != items:
                raise ValueError(f"output changed across rounds: {path}")
            identity = [report["config"], [v["input"] for v in report["results"]]]
            if not args.diagnose_rounding:
                identity.append(items)
            if reference is not None and reference != identity:
                raise ValueError(f"configuration or exact OCR output mismatch, inspect {path}")
            reference = identity
        for a, b in zip(pair["base"]["results"], pair["candidate"]["results"]):
            if a["items"] != b["items"]:
                differences.append(dict(round=n, image=a["input"][0],
                                        counts=[len(a["items"]), len(b["items"])],
                                        text_changed=[r[2] for r in a["items"]] != [r[2] for r in b["items"]]))
            rows.append([n, a["input"][0], a["p50"], b["p50"], a["p50"]/b["p50"]])
            print(*rows[-1], flush=True)
    if args.diagnose_rounding:
        (args.output/"differences.json").write_text(json.dumps(differences, indent=2), encoding="utf8")
        print(f"DIAGNOSTIC ONLY: {len(differences)}/{len(rows)} nonidentical pairs")
    import csv
    with (args.output/"summary.csv").open("w", newline="", encoding="utf8") as out:
        csv.writer(out).writerows([["round","image","base_ms","candidate_ms","speedup"], *rows])


if __name__ == "__main__":
    main()
