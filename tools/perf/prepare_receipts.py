"""Opt-in SROIE subset preparation. Do not redistribute input data with the binary."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

REPO = "zzzDavid/ICDAR-2019-SROIE"
REV = "27be4271b251c256f695acbade9a801bffe85994"


def download(url):
    with urlopen(url, timeout=45) as response:
        return response.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--pages", type=int, default=24, choices=range(1, 627), metavar="1..626")
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    tree = json.loads(download(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1"))
    if tree["sha"] != REV or tree["truncated"]:
        raise ValueError("unexpected source revision or incomplete tree")
    sha = {item["path"]: item["sha"] for item in tree["tree"]}
    for i in range(args.pages):
        for name in (f"box/{i:03}.csv", f"img/{i:03}.jpg"):
            dest = args.folder / Path(name).name
            data = dest.read_bytes() if dest.exists() else download(
                f"https://raw.githubusercontent.com/{REPO}/{REV}/data/{name}")
            blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            if blob != sha["data/" + name]:
                raise ValueError(f"unexpected file content: {name}")
            if not dest.exists():
                dest.write_bytes(data)
            if dest.suffix == ".jpg":
                with Image.open(dest) as image:
                    image.convert("RGB").save(dest.with_suffix(".ppm"))


if __name__ == "__main__":
    main()
