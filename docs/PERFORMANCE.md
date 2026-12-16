# Windows x64 CPU 性能复测

## 2026-12-16 本地开发版

Windows 10 19045，Ryzen 7 7735H（8 核 16 线程），MSVC 19.40.33813，Release x64，CPU FP32。原版为 v1.0.0（9b178f3），候选版使用同一套官方权重。输入为预读的 RGB 像素，墙钟覆盖生产 C ABI 调用至结果返回，不含模型加载、文件解码、结果复制及界面绘制。

| CTC 请求 | CPU 线程上限 | v1.0.0 ms | 候选 AUTO ms | 配对加速比 |
| --- | ---: | ---: | ---: | ---: |
| 短行 90×45 | 1 | 2120.83 | 126.08 | 17.01× |
| 原始行 290×45 | 1 | 2893.99 | 183.35 | 15.90× |
| 长行 870×45 | 1 | 10281.82 | 878.34 | 11.71× |
| 整页 500×500，16 行 | 8 | 2636.18 | 2628.18 | 1.01× |

3 轮独立进程，AB、BA、AB 交替。各进程先对首个输入测一次冷启动，之后每种输入预热 1 次、测 2 次。表中分别取每轮中位数的中位数和同轮耗时比的中位数。单行慢路径耗时较高，本轮缩短采样，不能推断生产 p95。原始行来自 tests/fixtures/line.ppm，短行截取其左侧，长行横向重复三次。整页样本 SHA-256 为 `a694ab9def7845b53470aab9f3b819d6469a7b652f820fa30799d918cede4743`。

单行改善主要来自原版 REC-CTC 未走分块矩阵内核。整页原本已经使用分块内核，三轮加速比 1.003～1.021，暂按持平处理。候选版另外对比了 4 线程 AUTO 和强制 AVX2，预热 1 次、测 3 次、3 轮，AUTO 三档分别为 74.86、102.54、401.56 ms。该组没有测试原版 4 线程。

| 请求 | 原版峰值工作集 MiB | 候选峰值工作集 MiB | 原版结束时私有内存 MiB | 候选结束时私有内存 MiB | 原版加载 ms | 候选加载 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 三档单行，1 线程 | 203.3 | 192.6 | 97.7 | 98.5 | 52.6 | 86.9 |
| 整页，8 线程 | 479.9 | 398.9 | 109.7 | 147.8 | 80.5 | 128.6 |

工作集为 Windows 进程 PeakWorkingSetSize，包含 Python、模型校验、文件映射、激活和输入。PrivateUsage 为调用完成后、销毁实例前的私有提交量。CPU 初始化时准备权重，随后释放原始模型映射，减少工作集的同时会增加私有内存和冷加载时间。以上均非独占的模型内存。

## 复测

在独立目录构建未修改的 v1.0.0，保留原始 DLL。当前源码从仓库根目录执行以下命令。Pillow 仅用于生成本地样本，第二个输入参数为自备整页图片。

```powershell
python tools/model/verify.py --runtime-only --full --ar
cmake -S . -B build/perf-cpu -G "Visual Studio 17 2022" -A x64 -DLWOCR_ENABLE_VULKAN=OFF
cmake --build build/perf-cpu --config Release --parallel
ctest --test-dir build/perf-cpu -C Release --output-on-failure
python tools/perf/fixtures.py build/perf-input build/page/page.ppm
$base = "build/perf-base/Release/lw_openocr.dll"
$dll = "build/perf-cpu/Release/lw_openocr.dll"
$lines = "build/perf-input/short.ppm","build/perf-input/normal.ppm","build/perf-input/long.ppm"
python tools/perf/run_ab.py --base $base --candidate $dll --threads 1 --warmup 1 --iterations 2 --rounds 3 --output build/compare-lines $lines
python tools/perf/run_ab.py --base $base --candidate $dll --threads 8 --mode full --warmup 1 --iterations 2 --rounds 3 --output build/compare-page build/page/page.ppm
```

每次指定新输出目录。默认预热 2 次、测 7 次、3 轮。可选模式为 ctc、ar、det、full、full-ar。通过 --batch 重复同一输入测试 REC 吞吐，耗时按请求统计。每轮 JSON 保留输入、模型、DLL 哈希、计时和输出。raw 中前 warmup 项属于预热，stages_ms 顺序与 lwocr_timing 一致。旧 DLL 缺少 ISA 查询时 actual 为 null。输出不一致时脚本报错并保留原始数据。

## 2026-12-16 整页 CPU 第二轮

基线 cf37a65，候选 DLL SHA-256 为 ff7c9da29dba33a772db43a21aa1cf0ed60d4e4efc055524d569ab18d8b106e9。检测的 NHWC 内部窗口按行复制，边界、拼接和 DCN 保留原路径。AVX2 向量化 BN 和注意力归一化，四个查询复用同一组值。保留 FP64 求和及原始归约顺序。

同机 500×500 商品页，16 行，FP32 AUTO，8 线程，完整 CTC。每进程冷启动后预热 1 次、测量 2 次，三轮 AB、BA、AB。各轮基线和新版分别为 3120.75 / 2912.55、3244.05 / 3103.59、3215.78 / 3041.43 ms。配对加速比中位数 1.057×。进程峰值工作集中位数从 397.1 增至 399.3 MiB。短样本结果仅适用于本次环境。

```powershell
python tools/perf/run_ab.py --base build/perf-cpu/cf37a65.dll --candidate build/perf-cpu/Release/lw_openocr.dll --mode full --threads 8 --warmup 1 --iterations 2 --rounds 3 --output build/whole-1 build/page/page.ppm
```

## 2026-12-16 | Whole-page CPU measurements

Windows x64, Ryzen 7 7735H, MSVC Release, AUTO, FP32, 8 threads, full CTC, 500×500 product page (16 lines). Same official weights, character set and resolution policy. Candidate SHA-256 `d946a8f36976d28eb59116c31d70ca4f50c1b16eddd28818d08852c483038459`. Three alternating process pairs per baseline, one warm-up after cold inference and two measured calls. Speedups are medians of within-pair ratios. Compare within each row because CPU speed varies across runs.

| Reference | Median ms reference → candidate | Paired speedup | Peak WS MiB | Private MiB | Load ms |
|---|---:|---:|---:|---:|---:|
| v1.0.0 | 2323.43 → 1919.98 | 1.206× | 480.0 → 392.1 | 110.5 → 139.8 | 70.2 → 108.7 |
| cf37a65 | 2581.13 → 2023.92 | 1.275× | 397.9 → 392.9 | 149.5 → 142.3 | 112.6 → 111.0 |

The 20-page regression corpus (including generated pages) matched all 283 result records from v1.0.0. This measures parity, not ground-truth CER. Separate runs on that set are excluded from speedup claims.

### Profiling

Use a separate MSVC static CRT build. Run a single process per trace file. The summary reads the last request.

```powershell
cmake -S . -B build/trace -G "Visual Studio 17 2022" -A x64 -DLWOCR_ENABLE_VULKAN=OFF -DCMAKE_CXX_FLAGS=/DLWOCR_TRACE=1
cmake --build build/trace --config Release --target lw_openocr --parallel
$env:LWOCR_TRACE_FILE = Join-Path (Get-Location) 'build/trace/final.csv'
python tools/perf/run_ab.py --base build/perf-cpu/cf37a65.dll --candidate build/trace/Release/lw_openocr.dll --threads 8 --mode full --warmup 0 --iterations 1 --output build/unused --child candidate build/page/page.ppm
python tools/perf/summarize_trace.py build/trace/final.csv --threads 8
```

CSV fields are lane, operation, layer, start/end ns, requested bytes, calls and three dimensions (line index/height/width for line events). Wall time merges overlapping intervals within each operation. Summed time counts parallel tasks separately. Both are inclusive. Allocation counters track ordinary C++ new requests in the DLL, exclude trace storage and do not measure live memory. The total adds only non-caller worker allocations to the caller scope. Occupancy counts time inside line tasks, including stalls. Tail time measures the interval between a lane's final line and batch completion. Nested modules overlap. Fused BN is included in convolution and Softmax in attention.

```powershell
python tools/perf/run_ab.py --base build/perf-cpu/cf37a65.dll --candidate build/perf-cpu/Release/lw_openocr.dll --mode full --threads 8 --warmup 1 --iterations 2 --rounds 3 --output build/whole-5 build/page/page.ppm
if($LASTEXITCODE){exit 1}
python tools/perf/run_ab.py --base build/perf-base/Release/lw_openocr.dll --candidate build/perf-cpu/Release/lw_openocr.dll --mode full --threads 8 --warmup 1 --iterations 2 --rounds 3 --output build/whole-5v1 build/page/page.ppm
if($LASTEXITCODE){exit 1}
python build/perf-compare.py whole-5 whole-5v1

```
