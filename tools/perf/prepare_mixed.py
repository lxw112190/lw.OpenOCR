"""Prepare a deterministic subset of generated OCR pages for run_ab and score_receipts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from PIL import Image


def prepare(source, output, count):
    pages = json.loads((source / "metadata.json").read_bytes())["images"]
    if not 1 <= count <= len(pages):
        raise ValueError("invalid page count")
    pages.sort(key=lambda page: (len(page["lines"]), page["file"]))
    output.mkdir(parents=True, exist_ok=False)
    for i in range(count):
        page = pages[(2*i+1)*len(pages)//(2*count)]
        src = source / page["file"]
        if src.parent != source or hashlib.sha256(src.read_bytes()).hexdigest() != page["sha256"]:
            raise ValueError(f"invalid source: {src}")
        dst = output / f"mixed-{i:03}.ppm"
        with Image.open(src) as im:
            if im.size != (page["width"], page["height"]):
                raise ValueError(f"shape mismatch: {src}")
            im.convert("RGB").save(dst)
        with dst.with_suffix(".csv").open("w", encoding="utf-8", newline="\n") as out:
            for line in page["lines"]:
                x, y, r, b = line["bbox"]
                text = line["text"]
                valid_box = 0 <= x < r <= page["width"] and 0 <= y < b <= page["height"]
                if not valid_box or text.splitlines() != [text]:
                    raise ValueError(f"invalid label: {src}")
                # Generator annotations are axis-aligned, including rotated lines.
                print(x, y, r, y, r, b, x, b, text, sep=",", file=out)
        print(dst.name, src.name, len(page["lines"]))


def check_text(folder, report):
    """Count exact whole lines per page, irrespective of geometry or order."""
    hits = refs = predictions = 0
    seen = set()
    for page in json.loads(report.read_bytes())["results"]:
        name, _, _, digest = page["input"]
        source = folder / name
        if source.parent != folder or name in seen or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"invalid page: {name}")
        seen.add(name)
        labels = source.with_suffix(".csv").read_text(encoding="utf8").splitlines()
        expected = Counter(line.split(",", 8)[8] for line in labels)
        actual = Counter(item[2] for item in page["items"])
        hits += sum((expected & actual).values())
        refs += len(labels)
        predictions += len(page["items"])
    if not seen or seen != {p.name for p in folder.glob("mixed-*.ppm")}:
        raise ValueError("incomplete page coverage")
    return dict(exact_lines=hits, references=refs, predictions=predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--report", type=Path, action="append",
                        help="score existing prepared pages against a run_ab JSON instead of preparing")
    args = parser.parse_args()
    if args.report:
        for report in args.report:
            print(report, check_text(args.output, report))
    elif args.source is None:
        parser.error("source required to prepare pages")
    else:
        prepare(args.source, args.output, args.count)
