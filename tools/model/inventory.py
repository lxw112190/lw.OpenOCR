"""Read only the verified snapshot's Safetensors header for M1."""
import json
import math
from collections import Counter
from verify import ROOT, verify

verify()
path = ROOT / "models/OpenOCRv2/rec_ctc/model.safetensors"
with path.open("rb") as stream:
    size = int.from_bytes(stream.read(8), "little")
    header = json.loads(stream.read(size))
metadata = header.pop("__metadata__", {})
total = sum(math.prod(item["shape"]) for item in header.values())
counts = Counter(item["dtype"] for item in header.values())
result = dict(file_bytes=path.stat().st_size, tensor_count=len(header),
              elements=total, dtype_counts=counts, metadata=metadata, tensors=header)
out = ROOT / "reference/pytorch/tensors.json"
out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
print(len(header), total, counts)
