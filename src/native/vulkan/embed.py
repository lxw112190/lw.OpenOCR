"""Embed checked compute modules. No shader compiler is needed at runtime."""
from pathlib import Path
import struct
import subprocess
import sys

target, compiler, validator, *sources = sys.argv[1:]
lines = []
for source in map(Path, sources):
    spv = Path(target).parent / (source.stem + ".spv")
    subprocess.run([compiler, "--target-env=vulkan1.1", "-O", str(source), "-o", str(spv)], check=True)
    subprocess.run([validator, "--target-env", "vulkan1.1", str(spv)], check=True)
    words = [str(x) + "u" for x, in struct.iter_unpack("<I", spv.read_bytes())]
    lines.append("static constexpr uint32_t code" + source.stem + "[]={")
    lines.extend(",".join(words[i:i+16]) + "," for i in range(0,len(words),16))
    lines.append("};")
Path(target).write_text("\n".join(lines) + "\n", encoding="ascii")
