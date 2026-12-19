# OpenOCRv2 接入

C 用户包含 lw_openocr.h 并链接 lw_openocr.lib。C# 用户引用 lw.OpenOCR.NET.dll。两者都将同版本 lw_openocr.dll 放在 x64 应用程序目录。SDK 支持 net48 和 net10.0。体验包采用 .NET Framework 4.8，请同时部署 sdk 目录中的依赖 DLL。

```csharp
using lw.OpenOCR;
using var engine = new OpenOcrEngine(new OpenOcrOptions(@"D:\Models\OpenOCRv2"));
var image = new PixelBuffer(bgr, width, height, stride, PixelFormat.Bgr8);
var result = engine.Run(image);
Console.WriteLine(result.Items[0].Text);
```

bgr 是从左上开始逐行排列的 byte[]，stride 为相邻两行间的字节数，必须为正。也可传 Rgb8 或 Gray8。不能传 PNG/JPEG 压缩字节。调用期间不要修改输入。RecognizeBatch 接受 1 至 4096 张单行图片，按 SourceIndex 关联输入。逻辑分组默认 32，微批上限 8，每个识别任务仍处理一行。按预处理后的精确尺寸分组，各组独立计算并恢复输入顺序。

C 调用顺序为 lwocr_config_init、设置 model_dir_utf8、lwocr_create、lwocr_run 或 lwocr_recognize_batch、lwocr_result_get、lwocr_result_free、lwocr_destroy。传入正确的 struct_size。视图中的 UTF-8 文本由结果对象持有，释放结果前复制。C# 已完成固定内存和结果复制。错误码非零时立即在当前线程读取 lwocr_last_error。

同一个引擎串行使用，重叠调用返回 BUSY (6)。等调用完成再销毁。每线程独立引擎会重复占用模型资源。支持 ABI 1，默认 CPU FP32、默认工作区。

## 整图和检测

在 lwocr_config_init 后将 cfg.mode 设为 LWOCR_FULL_CTC、LWOCR_FULL_AR 或 LWOCR_DET_ONLY。使用 lwocr_run，每次传一张图片。无文字时结果数量为 0。每个区域的 source_index 为 0，表示第一个输入，区域序号由结果下标确定。仅检测时没有文本和识别分数，检查 flags。所有坐标是原图像素。四点框按左上、右上、右下、左下排列。det_ms 包含预处理、网络和轮廓后处理。

```csharp
using lw.OpenOCR;
using var engine = new OpenOcrEngine(new OpenOcrOptions(modelDirectory) { Mode = OcrMode.Full });
var page = engine.Run(new PixelBuffer(bgr, width, height, stride, PixelFormat.Bgr8));
foreach (var region in page.Items)
    Console.WriteLine($"{region.Text}  {region.DetScore}  {region.RecScore}");
```

OcrMode.Detect 只需要 det 子目录。SDK 会复制 Polygon 和 Quad。整图模式按检测顺序分批裁剪，再按尺寸分组执行 REC 并恢复顺序。单行接口仍默认 OcrMode.Line。

多线程 CPU 整图识别共用一个线程池完成裁剪和识别。默认 CTC 配置可在同一工作队列中调度最多 128 个裁图，单个尺寸组的逻辑批上限仍为 32。裁图 RGB 像素按每个窗口 32 MiB 预留预算，单张有效裁图超过预算时单独处理。此预算不包括模型、原图或推理工作区。

### CPU 指令集与并行

CPU FP32 下可通过 `cfg.cpu_isa` 或 C# 的 `OpenOcrOptions.RequestedIsa` 设置执行策略，默认 AUTO。线程上限包含调用者，单行、整图和检测共用同一套策略。多行优先按行并行。只有一个识别任务时，可在较大的矩阵乘法和注意力中分工。逻辑分组不等于将多行合并为一个张量。

| C 配置 | C# 配置 | 行为 |
| --- | --- | --- |
| LWOCR_ISA_AUTO | CpuIsa.Auto | x64 优先 AVX2，缺少 AVX2 时可用 SSE2，其他平台回退至标量 |
| LWOCR_ISA_SCALAR | CpuIsa.Scalar | 跳过手写 SIMD 内核，编译器仍可自动向量化 |
| LWOCR_ISA_AVX2 | CpuIsa.Avx2 | 硬件或系统不支持时返回 LWOCR_UNSUPPORTED |

`lwocr_get_cpu_isa(ctx, &actual)` 查询实例选择的 CPU 指令集，SSE2 只用于报告。查询 Vulkan 实例返回 LWOCR_UNSUPPORTED。ABI 仍为 1，现有结构体大小不变。C# 使用 `engine.GetCpuIsa()`，旧 DLL 缺少查询函数或使用 Vulkan 时返回 null。需要精确指定执行路径时请配套使用新版 DLL。CPU 执行特定算子时可使用其标量实现。

### 计时口径

同一调用内设置 lwocr_config.threads 或 OpenOcrOptions.Threads（1–8，默认 1）。识别任务共享只读权重，按原输入顺序返回。DET 在同一线程预算内按空间区域并行，检测结束后再执行 REC。crop_ms 为本次调用各裁剪窗口的墙钟时间之和，包含调度等待。各 REC 阶段时间为线程用时之和，可能超过 TotalMs，端到端比较使用 TotalMs。

### AR 接口

| C 模式 | .NET 模式 | 模型目录 |
|---|---|---|
| LWOCR_REC_AR (4) | OcrMode.LineAr | rec_ar |
| LWOCR_FULL_AR (5) | OcrMode.FullAr | det 和 rec_ar |

沿用 ABI 1。选择模式后创建新引擎，单行可批量调用，整图每次一张。每行独立维护 KV 缓存。CPU 的 rec_head_ms 包括 AR 生成，decode_ms 为文字后处理。空序列的置信度为 0，避免官方 Python 的 NaN 无法导出标准 JSON。

```csharp
using var ar = new OpenOcrEngine(new OpenOcrOptions(modelDirectory) {
    Mode = OcrMode.FullAr, Threads = 4
});
var result = ar.Run(new PixelBuffer(bgr, width, height, stride, PixelFormat.Bgr8));
```

## 可选 Vulkan FP32

```csharp
foreach (var gpu in OpenOcrEngine.GetVulkanDevices())
    Console.WriteLine($"{gpu.Index}  {gpu.Name}");
using var engine = new OpenOcrEngine(new OpenOcrOptions(modelDirectory) {
    Backend = OcrBackend.Vulkan, DeviceIndex = -1, Mode = OcrMode.Full
});
var result = engine.Run(new PixelBuffer(bgr, width, height, stride, PixelFormat.Bgr8));
Console.WriteLine(engine.GetBackendInfo());
```

- 使用匹配的新版 SDK 与 DLL。C 调用 lwocr_config_init 后设置 backend=LWOCR_VULKAN，precision=LWOCR_FP32，cpu_isa 保留 AUTO。device_index=-1 在满足条件的设备中优先选独显，指定索引时不会替换为其他设备。CPU 默认不探测 Vulkan。CPU-only DLL 不链接 Vulkan，GPU 构建在 MSVC 下延迟加载。没有可用设备、驱动或工作区不足时显式失败，设备丢失时销毁后重建。未实现 LWOCR_AUTO、FP16。
- lwocr_vulkan_devices 先传空数组和 0 获取数量，再提供 lwocr_device 数组。使用返回的物理索引，不假定连续。lwocr_backend_info 返回实际设备和当前实例累计的 dispatch 次数。CPU 返回 -1 和 0。不得与同一实例的推理并发。
- 使用一个设备本地存储缓冲区，包含重排后的 FP32 权重与激活工作区。要求 maxStorageBufferRange 能容纳整个缓冲区。工作区上限 max_workspace_bytes 只约束激活，0 使用默认值，单行 32 MiB，含 DET 512 MiB，另有 32 MiB 主机可见一致性中转区。驱动开销和常驻权重另计。每个实例独立分配。设备需要支持 128 线程计算组和至少 9 KiB 共享内存。
- GPU 按行串行执行，threads 不增加 GPU 队列数。rec_encoder_ms 计入整个识别网络、提交等待和结果回传，rec_head_ms 不单独拆分。total_ms 为调用墙钟时间，不含引擎初始化。AR 视觉特征和 KV 缓存在 GPU 上，每步回传一个类别和概率。CTC 按时间步回传同样的二元组，在 CPU 合并重复、去空白。
- 源码硬件测试可在配置时同时传入 -DLWOCR_TEST_VULKAN=ON。要求 build/line.ppm、build/page/page.ppm、build/page/regions.json、build/ar/regions.json 和完整模型。python tests/parity/vulkan.py --index 0 可指定设备。默认 CTest 不要求显卡。
