import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
result = subprocess.check_output([sys.argv[1], "inspect", "--model", root/"models/OpenOCRv2",
                                  "--component", "rec_ctc", "--json"])
expected = json.loads((root/"reference/pytorch/tensors.json").read_bytes())
if json.loads(result) != expected:
    raise SystemExit("native inventory differs from Python")
print("matched", expected["tensor_count"], "tensors")
