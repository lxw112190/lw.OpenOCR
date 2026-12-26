# lw.OpenOCR

[English](README.md) · **简体中文** · [下载 Windows 体验包](https://github.com/lxw112190/lw.OpenOCR/releases) · [C / C# 接入](docs/ABI.md)

**在 Windows 上离线识别整页文档或单行文字。** 拖入图片，点击「开始识别」，左侧显示文字区域，右侧可直接复制文本。点击某个文字框即可核对该行的识别结果和分数。

![WinForms 实测，左侧标出商品图片中的文字区域，右侧显示识别出的 16 行文字](assets/winforms.png)

推荐下载 **CPU-with-models.zip**。使用兼容 Vulkan 1.1 的显卡和驱动时，也可下载 **Vulkan-with-models.zip** 体验版，在设备列表中选择显卡。两个版本都包含检测、CTC 和 AR 模型。上图为 Vulkan + CTC。

## v1.2.0 整图识别性能

在 24 张 SROIE 真实收据上，RTX 4060 Laptop 使用 CTC 识别一张收据平均用时从 496 ms 降到 **328 ms**。与 v1.1.0 相比，1,503 条结果的文本、顺序、分数和区域坐标全部一致。

下表使用另一组 12 页中英混排合成图，列出每页平均耗时。

| 设备与解码方式 | v1.1.0 | v1.2.0 | 耗时下降 |
|---|---:|---:|---:|
| NVIDIA RTX 4060 Laptop · CTC | 221.33 ms | 132.51 ms | 40.13% |
| NVIDIA RTX 4060 Laptop · AR | 355.21 ms | 222.16 ms | 37.46% |
| AMD Radeon Graphics · CTC | 793.38 ms | 549.12 ms | 30.79% |
| AMD Radeon Graphics · AR | 1,109.60 ms | 771.05 ms | 30.51% |
| Ryzen 7 7735H · 8 线程 · CTC | 1,608.42 ms | 1,407.64 ms | 12.48% |
| Ryzen 7 7735H · 8 线程 · AR | 1,760.28 ms | 1,553.92 ms | 11.72% |

两版均在同一台 Windows x64 笔记本上使用 Release FP32 和相同模型。计时覆盖预热后的检测、裁剪和识别，不含模型加载、图片解码与界面绘制。按同一设备和解码方式逐组对比，每组的 116 条输出均与旧版一致。[测试方法、内存与精度](docs/PERFORMANCE.md#v120)

## 下载即用

1. 打开 [GitHub Releases](https://github.com/lxw112190/lw.OpenOCR/releases)，在最新正式版的 **Assets** 中下载含模型的 **Windows x64** 体验包（ZIP）。请勿选择 **Source code** 源码压缩包。
2. 完整解压 ZIP，保留 `app` 内的模型和依赖文件。Windows x64 需要 .NET Framework 4.8 或更高的 4.x 版本。无需安装 Python、Git LFS、.NET SDK 或另行下载权重。
3. 双击 `app/lw.OpenOCR.WinForms.exe`。默认使用整图识别和 CTC，打开图片、拖放或按 Ctrl+V 粘贴，再点「开始识别」。手边没有图片时，可以点击「单行样例」试跑，处理文档前请切回「整图识别」。

滚轮缩放，拖动查看细节，双击恢复全图。单个文件上限 64 MiB，解码后最多 4,000 万像素。整图模式先定位并裁剪文字行，再逐行识别。暂不包含 PDF 解析和整页方向分类。

## 模式与模型

| 模式 | OpenOCRv2 子目录 | 输出 |
| --- | --- | --- |
| 整图识别 | `det` + `rec_ctc` 或 `rec_ar` | 文字、区域、检测分数和识别分数，可导出 TXT / JSON |
| 仅检测 | `det` | 原图坐标下的 14 点轮廓、四点框和检测分数，可导出 JSON |
| 单行识别 | `rec_ctc` 或 `rec_ar` | 已裁剪文字行的文本和识别分数 |

- **CTC** 并行预测字符，**AR** 逐个生成字符。二者使用独立权重，可用同一张图对照结果。
- **CPU** 自动选择可用的 AVX2 矩阵内核。所有模式均可选择 1～8 个 CPU 线程，Studio 默认最多 4 个。多行共享线程池，单行可按计算量并行执行矩阵乘法和多头注意力。比较耗时请看推理总耗时，跨行并行时线程累计时间可能更长。
- **Vulkan** 需启用 GPU 的构建和兼容的 Vulkan 1.1 驱动。在设备列表选择自动或指定显卡。切换模式或设备后保留原图，下一次运行时加载相应模型。

## 开发接入

C++17 原生 FP32 推理引擎直接读取 [OpenOCRv2 固定版本](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/8737eab03a270d2707c0b8ae7ad62b21b55650c7) 的 Safetensors、JSON 和字典，无需模型转换或 ONNX Runtime。提供 C ABI、命令行和 C# SDK（源码支持 net48 和 net10.0）。体验包的 `sdk` 目录包含原生库、头文件和 net48 程序集。

下例中 `modelDirectory` 指向 `app/models/OpenOCRv2`，`bgr` 为解码后的 BGR 字节数组，`stride` 为每行字节数。已裁好的单行可用 `OcrMode.Line` 跳过检测。

```csharp
using lw.OpenOCR;

using var engine = new OpenOcrEngine(new OpenOcrOptions(modelDirectory) {
    Mode = OcrMode.Full, Threads = 4
});
var page = engine.Run(new PixelBuffer(bgr, width, height, stride, PixelFormat.Bgr8));
foreach (var line in page.Items)
    Console.WriteLine($"{line.RecScore:P1}  {line.Text}");
```

更多示例见 [ABI 和 SDK](docs/ABI.md) 与 [模型约定](docs/MODEL_CONTRACT.md)。

## 从源码构建

需要 Git LFS、VS 2022 的 C++ x64 工具、CMake 3.24+、Python 3.12、.NET 10 SDK 和 .NET Framework 4.8 开发包。Python 用于构建验证和参考测试。三份权重通过 Git LFS 获取，使用普通源码 ZIP 时可能只有指针文件。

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

为已有构建启用 GPU 时，先安装带 `glslc` 和 `spirv-val` 的 Vulkan SDK，在 CMake 配置命令后加 `-DLWOCR_ENABLE_VULKAN=ON`，重新编译原生库和桌面程序。CLI 读取 P6 RGB PPM 图片。GPU 构建可将整图命令的 `--threads 4` 换成 `--backend vulkan`。

```powershell
$cli = "./build/win-x64/Release/lw_openocr_cli.exe"
& $cli rec --model models/OpenOCRv2 --image tests/fixtures/line.ppm
& $cli full --model models/OpenOCRv2 --image page.ppm --threads 4
& $cli full-ar --model models/OpenOCRv2 --image page.ppm --threads 4
```

带模型的本地包生成在 `artifacts/`。解压后可在该目录运行以下命令。完整 PyTorch 对照测试另需通过 `python tools/model/fetch.py --full --ar` 获取锁定的参考源码，并生成测试数据。

```powershell
./verify-offline.ps1 -Model ./app/models/OpenOCRv2 -Full -Ar -DesktopSample
```

## 许可证

lw.OpenOCR 的原创代码采用 [MIT 许可证](LICENSE)。OpenOCRv2 模型沿用上游 Apache-2.0 许可，第三方组件保留各自许可，详见 [第三方声明](THIRD_PARTY_NOTICES.md)。

## 联系与支持

- 作者：天天代码码天天
- QQ：819069052
- QQ Group: 天天代码码天天 | 群号: 264292622

如果项目对你有帮助，可以扫码支持维护：

<img src="assets/sponsor.jpg" alt="支持维护" width="220">
