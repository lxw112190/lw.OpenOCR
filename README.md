# lw.OpenOCR

**English** · [简体中文](README.zh-CN.md) · [Download Windows Studio](https://github.com/lxw112190/lw.OpenOCR/releases) · [C and C# integration](docs/ABI.md)

**Read documents and cropped text lines offline on Windows.** Drop an image into Studio and start recognition. Select a text region on the left to check its transcription and scores on the right, then copy the text or export the results.

![WinForms Studio showing a product label with 16 detected regions and the recognized text](assets/winforms.png)

Download **CPU-with-models.zip** for general use. To try GPU inference, choose **Vulkan-with-models.zip** and select an adapter in Studio. This preview requires a compatible Vulkan 1.1 driver. Both packages include the detector and both recognizers. The screenshot shows Vulkan with CTC. Studio has a Chinese interface.

## v1.2.0 full-page performance

On 24 real SROIE receipts, full-page CTC on an RTX 4060 Laptop GPU took **328 ms per receipt**, down from 496 ms. All 1,503 predictions matched v1.1.0 in text, order, scores and region coordinates.

The table shows mean time per page on a separate set of 12 synthetic pages with Chinese and English text.

| Device and decoder | v1.1.0 | v1.2.0 | Time saved |
|---|---:|---:|---:|
| NVIDIA RTX 4060 Laptop · CTC | 221.33 ms | 132.51 ms | 40.13% |
| NVIDIA RTX 4060 Laptop · AR | 355.21 ms | 222.16 ms | 37.46% |
| AMD Radeon Graphics · CTC | 793.38 ms | 549.12 ms | 30.79% |
| AMD Radeon Graphics · AR | 1,109.60 ms | 771.05 ms | 30.51% |
| Ryzen 7 7735H · 8 threads · CTC | 1,608.42 ms | 1,407.64 ms | 12.48% |
| Ryzen 7 7735H · 8 threads · AR | 1,760.28 ms | 1,553.92 ms | 11.72% |

Windows x64, Release FP32, same laptop and models. Timings cover detection, cropping and recognition after warm-up, excluding model loading, image decoding and display. Each comparison uses the same device and decoder. All 116 results matched the previous version in each test. [Method, memory and accuracy](docs/PERFORMANCE.md#v120)

## Try it on Windows

1. Open [GitHub Releases](https://github.com/lxw112190/lw.OpenOCR/releases). Under **Assets** for the latest stable release, download the **Windows x64** Studio ZIP with models. Skip the **Source code** archives.
2. Extract the entire ZIP. Keep the model folders and DLLs inside `app`. You need Windows x64 and .NET Framework 4.8 or a later 4.x version. The app runs without Python, Git LFS, the .NET SDK or a separate model download.
3. Run `app/lw.OpenOCR.WinForms.exe`. Studio defaults to full-page recognition with CTC. Open an image (打开图片), drop one into the preview or paste with Ctrl+V, then click **开始识别**. To try the built-in line sample, click **单行样例**. Switch back to **整图识别** for documents.

Use the wheel to zoom, drag to pan and double-click to fit. Studio accepts files up to 64 MiB and decoded images up to 40 million pixels. Full-page recognition detects and crops lines before reading them. PDF parsing and page orientation classification are outside the current scope.

## Modes and models

| Studio mode | OpenOCRv2 subfolders | Results |
| --- | --- | --- |
| Full page · 整图识别 | `det` plus `rec_ctc` or `rec_ar` | Text, regions and scores, with TXT and JSON export |
| Detection · 仅检测 | `det` | 14-point contours, quadrilaterals and detection scores in JSON, using original image coordinates |
| Single line · 单行识别 | `rec_ctc` or `rec_ar` | Text and recognition score for a cropped line |

- **CTC** predicts characters in parallel. **AR** generates them sequentially. Each recognizer uses its own weights. Switch decoders to compare results on the same image.
- **CPU** selects AVX2 matrix kernels when supported. Studio allows 1–8 CPU threads in all modes and defaults to up to four. Multiple lines share a worker pool. For a single line, larger matrix projections and attention heads can run in parallel. Compare wall time using `TotalMs` because cumulative worker time can exceed it.
- **Vulkan** requires a GPU-enabled build and a compatible Vulkan 1.1 driver. Choose automatic device selection or a specific adapter. Changing modes or devices keeps the current image and loads the required models on the next run.

## Integrate the engine

The C++17 FP32 engine reads the [pinned OpenOCRv2 release](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/8737eab03a270d2707c0b8ae7ad62b21b55650c7) directly from Safetensors, JSON and character dictionaries. It runs without a conversion step or ONNX Runtime. Use the C ABI, CLI or C# SDK. The source targets net48 and net10.0. The desktop package includes the native library, C header and net48 assemblies in `sdk`.

In this example, `modelDirectory` points to `app/models/OpenOCRv2`, `bgr` contains decoded BGR bytes and `stride` is the row pitch in bytes. Use `OcrMode.Line` to skip detection for a pre-cropped line.

```csharp
using lw.OpenOCR;

using var engine = new OpenOcrEngine(new OpenOcrOptions(modelDirectory) {
    Mode = OcrMode.Full, Threads = 4
});
var page = engine.Run(new PixelBuffer(bgr, width, height, stride, PixelFormat.Bgr8));
foreach (var line in page.Items)
    Console.WriteLine($"{line.RecScore:P1}  {line.Text}");
```

See the [ABI and SDK examples](docs/ABI.md) and [model contract](docs/MODEL_CONTRACT.md) for details in Chinese.

## Build from source

Install Git LFS, Visual Studio 2022 with x64 C++ tools, CMake 3.24+, Python 3.12, the .NET 10 SDK and the .NET Framework 4.8 Developer Pack. Python supports build validation and reference tests. Clone with Git LFS to get all three weights. Source ZIPs may contain only LFS pointers.

```powershell
git lfs install
git clone https://github.com/lxw112190/lw.OpenOCR.git
cd lw.OpenOCR
git lfs pull
python tools/model/verify.py --runtime-only --full --ar
cmake -S . -B build/win-x64 -G "Visual Studio 17 2022" -A x64
cmake --build build/win-x64 --config Release --parallel
ctest --test-dir build/win-x64 -C Release --output-on-failure
dotnet build src/dotnet/lw.OpenOCR.sln -c Release
./tools/package.ps1 -Model models/OpenOCRv2 -IncludeModels
```

To build with Vulkan, install the Vulkan SDK with `glslc` and `spirv-val`, add `-DLWOCR_ENABLE_VULKAN=ON` to the CMake configure command and rebuild the native and desktop targets. The CLI reads P6 RGB PPM files. In a GPU build, replace `--threads 4` with `--backend vulkan` for GPU inference.

```powershell
$cli = "./build/win-x64/Release/lw_openocr_cli.exe"
& $cli rec --model models/OpenOCRv2 --image tests/fixtures/line.ppm
& $cli full --model models/OpenOCRv2 --image page.ppm --threads 4
& $cli full-ar --model models/OpenOCRv2 --image page.ppm --threads 4
```

The package appears under `artifacts/`. Run the following command from the extracted folder. Full PyTorch parity tests also require `python tools/model/fetch.py --full --ar` to fetch the pinned reference code and locally generated fixtures.

```powershell
./verify-offline.ps1 -Model ./app/models/OpenOCRv2 -Full -Ar -DesktopSample
```

## License

Original lw.OpenOCR code is available under the [MIT License](LICENSE). The OpenOCRv2 models retain their upstream Apache-2.0 license. See [third-party notices](THIRD_PARTY_NOTICES.md) for model provenance and dependency licenses.

## Contact and support

- Author: 天天代码码天天
- QQ: 819069052
- QQ Group: 天天代码码天天 | Group ID: 264292622

If this project helps you, scan the QR code with WeChat to support maintenance.

<img src="assets/sponsor.jpg" alt="Support project maintenance" width="220">
