---
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - ocr
  - text-detection
  - text-recognition
  - openocrv2
---

# OpenOCRv2

[Technical report (arXiv:2612.19433)](https://arxiv.org/abs/2612.19433) · [Try the live demo](https://huggingface.co/spaces/hugging-apps/openocrv2)

OpenOCRv2 detects and recognizes text in scenes and documents. Both the AR and CTC recognizers support **229 languages across 10 scripts**.

Load the detector and either recognizer with `torch` and `transformers`. Use `subfolder=` to download only the models you need.

## Language Support

OpenOCRv2 supports Latin, Cyrillic, Chinese (Simplified and Traditional), Japanese, Korean, Arabic, Devanagari (Hindi), Bengali (Bangla), Thai, and Tibetan. You can use either recognizer without specifying the input language.

## Architecture

OpenOCRv2 builds on the OpenOCR Team's research in text detection and
recognition. The detector carries forward the low-rank contour representation
of [LRANet](https://arxiv.org/abs/2306.15142) and the complementary dense and
sparse supervision of [Prism](https://arxiv.org/abs/2611.26254). It pairs a
compact HGNetV2-B4 backbone with deformable adapters at strides 8 and 16 to
follow the geometry of text.

The recognizers extend [SVTR](https://arxiv.org/abs/2205.00159) and
[SVTRv2](https://arxiv.org/abs/2411.15858).
Their visual encoder uses local ConvNeXt blocks followed by global
self-attention with two-dimensional rotary position embeddings. Both use
the same encoder design with independently trained weights. The AR recognizer
decodes one token at a time from the two-dimensional features. The CTC
recognizer pools along the height and predicts all positions in parallel.
Either recognizer can be paired with the same detector.

| Subfolder | Model | Architecture | Params | Weights |
| --- | --- | --- | ---: | ---: |
| `det/` | **OpenOCRv2-Det** | LRANet and Prism contour detection with deformable adapters | 9.4M | 36 MB |
| `rec_ctc/` | **OpenOCRv2-Rec-CTC** | Visual encoder derived from SVTRv2 with a parallel CTC head | 22.0M | 85 MB |
| `rec_ar/` | **OpenOCRv2-Rec-AR** | Visual encoder derived from SVTRv2 with an autoregressive decoder | 36.7M | 141 MB |

## Requirements

For Windows CPU inference, install these versions in a fresh Python 3.11
virtual environment:

```powershell
pip install torch==2.14.0 transformers==5.22.2 safetensors==0.8.0 numpy==2.2.6 pillow==12.3.0 opencv-python-headless==5.0.0.93
```

For NVIDIA GPU inference, install a CUDA-enabled build of `torch` using the
[PyTorch installation guide](https://pytorch.org/get-started/locally/). Use the
same versions of the other packages.

`opencv-python-headless` is only needed for the crop step (`det.ocr(...)`).
Polygon detection (`det.detect(...)`) and recognition (`rec.recognize(...)` on
already-cropped images) work without it.

> If you see `Run pip install cv2` — that is transformers' fallback hint and the
> package name does not exist. Install `opencv-python-headless` instead.

OpenOCRv2 does not require `torchvision`. If importing the model raises
`operator torchvision::nms does not exist`, use a clean environment with the
packages above, or install a `torchvision` build that matches your `torch`.

## Usage

- **CTC (`rec_ctc`)** is the faster recognizer. Use it when throughput or latency matters most.
- **AR (`rec_ar`)** is the accuracy-focused recognizer. It decodes one token at a time, so it is slower.

Each example runs on CUDA when `torch.cuda.is_available()` is true and uses CPU
otherwise. Pass NumPy images as shown. The models move their input tensors to the
selected device, while OpenCV cropping stays on the CPU.

`det.detect()` and `rec.recognize()` already disable gradient recording for the
model forward passes. `det.ocr()` uses both methods.

### Full-page OCR

Replace `page.jpg` with a page or scene image. Each example prints the text in
reading order and each region's recognition score, text, and quadrilateral.

#### CTC (speed-focused)

```python
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

REPO = "Yesianrohn/OpenOCRv2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with Image.open("page.jpg") as source:
    image = np.asarray(source.convert("RGB"))

det = AutoModel.from_pretrained(REPO, subfolder="det", trust_remote_code=True).to(device).eval()

rec = AutoModel.from_pretrained(REPO, subfolder="rec_ctc", trust_remote_code=True).to(device).eval()
result = det.ocr(image, rec)

print("CTC — text in reading order")
print("\n".join(result["text"]))
print("Score, text, quadrilateral")
for region in result["regions"]:
    print(f'{region["rec_score"]:.3f}', region["text"], region["quad"].tolist())
```

#### AR (accuracy-focused)

```python
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

REPO = "Yesianrohn/OpenOCRv2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with Image.open("page.jpg") as source:
    image = np.asarray(source.convert("RGB"))

det = AutoModel.from_pretrained(REPO, subfolder="det", trust_remote_code=True).to(device).eval()

rec = AutoModel.from_pretrained(REPO, subfolder="rec_ar", trust_remote_code=True).to(device).eval()
result = det.ocr(image, rec)

print("AR — text in reading order")
print("\n".join(result["text"]))
print("Score, text, quadrilateral")
for region in result["regions"]:
    print(f'{region["rec_score"]:.3f}', region["text"], region["quad"].tolist())
```

### Optional OCR settings

`det.ocr(image, rec)` works with the defaults below. The same options work
with both recognizers.

| Option | Default | When to use it |
| --- | --- | --- |
| `reading_order` | `"top_left"` | Use `"layout"` for full-page OCR. It groups regions into rows and reads clearly separated columns from left to right. The default sorts by the upper-left corner of each region, first by vertical position and then by horizontal position. |
| `deduplicate` | `False` | Set to `True` to suppress highly overlapping regions with identical transcriptions and contained regions whose text is a substring of a confident enclosing line with compatible geometry. |
| `batch_size` | `32` | Sets the recognition batch size. See [Batching](#batching). |
| `drop_score` | `0.0` | Set a higher value to filter out regions with recognition confidence below that value. |

For a document with several columns:

```python
result = det.ocr(image, rec, reading_order="layout")
```

To also suppress duplicate regions:

```python
result = det.ocr(image, rec, reading_order="layout", deduplicate=True)
```

Layout sorting runs after recognition and keeps each region's coordinates, text,
and confidence scores. The `text` and `regions` lists follow the same order.
Use the default order for predominantly vertical text or when you need the
original coordinate order.

### Detection only

Pass the full RGB image to the detector. It returns polygons in original image
pixel coordinates and a detection score for each polygon.

```python
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

REPO = "Yesianrohn/OpenOCRv2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with Image.open("page.jpg") as source:
    image = np.asarray(source.convert("RGB"))

det = AutoModel.from_pretrained(REPO, subfolder="det", trust_remote_code=True).to(device).eval()
page = det.detect([image])[0]

for polygon, score in zip(page["polygons"], page["scores"]):
    print(f"{score:.3f}", polygon.tolist())
```

### Recognition only

Use one upright text line per crop. The recognizers take a list of BGR
`uint8` arrays and return `(text, confidence)` pairs in input order.

#### CTC (speed-focused)

```python
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

REPO = "Yesianrohn/OpenOCRv2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

crop_paths = ["line_1.jpg", "line_2.jpg"]
crops = []
for path in crop_paths:
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"))
    crops.append(rgb[..., ::-1].copy())  # RGB -> BGR

rec = AutoModel.from_pretrained(REPO, subfolder="rec_ctc", trust_remote_code=True).to(device).eval()
print("CTC — text and confidence")
for path, (text, confidence) in zip(crop_paths, rec.recognize(crops)):
    print(f"{path}: {text} ({confidence:.3f})")
```

#### AR (accuracy-focused)

```python
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

REPO = "Yesianrohn/OpenOCRv2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

crop_paths = ["line_1.jpg", "line_2.jpg"]
crops = []
for path in crop_paths:
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"))
    crops.append(rgb[..., ::-1].copy())  # RGB -> BGR

rec = AutoModel.from_pretrained(REPO, subfolder="rec_ar", trust_remote_code=True).to(device).eval()
print("AR — text and confidence")
for path, (text, confidence) in zip(crop_paths, rec.recognize(crops)):
    print(f"{path}: {text} ({confidence:.3f})")
```

If you crop yourself, keep these two details — they are the difference between
correct output and silently degraded output:

- Quad order is TL, TR, BR, BL after `cv2.minAreaRect` + sort-by-x, not
  sort-by-angle.
- Crops taller than 1.5× their width must be rotated 90° before recognition,
  or vertical text comes back wrong.

`det.ocr` already does both. `modeling_openocrv2_det` exposes the helpers as
`polygon_to_quad` and `get_rotate_crop_image` if you want to reuse them.

### Batching

`rec.recognize(crops, batch_size=32, micro_batch_size=8)`:

- `batch_size` is the **logical** batch — it decides the padding size, and the
  attention length changes with it, so predictions depend on it.
- `micro_batch_size` is how many run per forward pass (memory only, does not
  affect output).

Accuracy figures were produced with `batch_size=32`. Changing it will shift
results slightly.

## Preprocessing contracts

These must match the pipeline the weights were frozen with, or output changes:

- **Detection:** RGB, letterbox to 1600×1600 with zero padding, ImageNet
  normalisation (mean `[123.675, 116.28, 103.53]`, std `[58.395, 57.12, 57.375]`).
- **Recognition:** aspect-preserving resize onto the ladder
  `[[64,64], [96,48], [112,40], [128,32]]` (width, height), then
  `(x/255 - 0.5) / 0.5`, zero-padded to the batch maximum.

Defaults live in each `config.json` (`preprocess`, `image_size`, thresholds) and
are applied automatically.

## Files

```text
modeling_openocrv2_det.py
modeling_openocrv2_rec_ctc.py
modeling_openocrv2_rec_ar.py
det/
├── config.json
└── model.safetensors           # 447 tensors, incl. the 14x28 polygon basis
rec_ctc/  rec_ar/
├── config.json
├── model.safetensors
└── characters.json             # 19685 / 19687-entry alphabet, bundled
```

The `auto_map` entries resolve modeling modules from the repository root.
The `subfolder` argument selects the config and weights. To load a local
download, pass the path to its root in place of `REPO` and keep `subfolder=`.

The character table ships inside each recogniser repo, so decoding needs nothing
beyond `from_pretrained`.

## Citation

```bibtex
@misc{ye2026openocrv2technicalreport20,
      title={OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems},
      author={Xingsong Ye and Yongkun Du and Yuchen Su and Yanglin Huang and Zhixian Li and Cong Xu and Leyu Zhou and Conghan Yue and Zuxuan Wu and Yu-Gang Jiang and Zhineng Chen},
      year={2026},
      eprint={2612.19433},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.19433},
}
```
