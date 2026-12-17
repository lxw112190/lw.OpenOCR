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
cmake -S . -B build/trace -G "Visual Studio 17 2022" -A x64 -DLWOCR_ENABLE_VULKAN=OFF "-DCMAKE_CXX_FLAGS=/DWIN32 /D_WINDOWS /EHsc /DLWOCR_TRACE=1"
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

## 2026-12-16 | 整页 FP32 分块计算与内存复用

基线为 `8a1d0b5`，候选 DLL SHA-256 为 `3807817862d2c5eb554326c6699afb49a1b398228d919d338126bdd45c511f51`。Windows x64、Ryzen 7 7735H、MSVC Release、CPU AUTO，使用原有模型与分辨率策略。以下是同机交替启动独立进程测得的完整 CTC 调用，未打开诊断采集。

| 500×500 商品页，16 行 | 基线 ms | 候选 ms | 配对加速中位数 | 峰值工作集 MiB | 结束时私有内存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 线程，4 轮 | 1924.50 | 1804.58 | 1.080× | 392.4 → 355.9 | 140.7 → 142.1 |
| 4 线程，2 轮短测 | 2649.25 | 2577.63 | 1.029× | 389.8 → 346.6 | 139.0 → 138.7 |

8 线程各轮速度比为 1.069、1.093、1.090、1.022。每进程先测一次冷调用，随后预热一次、测三次。4 线程在冷调用后直接测两次，仅供参考。表中两列耗时独立取中位数，速度比先在每轮内计算再取中位数。

### 实现和复测

- DET 按输入通道顺序分段累加聚合层，及时释放前一层。每个检测请求共用一片按固定模型前段三张同时存活特征图计算的 195.3125 MiB 工作区。空间不足或碎片过大时另行分配，跟踪事件为 `det.overflow`。池化按行分区，预先保留分区交界行。DCN 双线性采样使用 AVX2，扩展层按 48 个位置分块执行投影、BN 和残差加法。
- REC 复用 6×16 AVX2 内核的分块策略处理大投影和下采样。Softmax 保持原有 exp 函数和 FP64 求和顺序。采集已分别记录 `attention.qk`、`attention.softmax`、`attention.pv`。采集版会额外记录大量小事件，只用于诊断。
- 同图独立采样中，普通 C++ new 累计请求从上轮 1524.85 MiB 降至 540.97 MiB，未触发 DET 溢出分配。DET 886.56 ms、REC 926.16 ms。跨行任务占用率 93.97%。QK、Softmax、PV 的线程累计分别为 403.51、1916.22、349.62 ms，包含线程间重叠。
- 本地另行编译的 FMA 实验在该图保留了 16 行文字，但区域坐标和部分分数有变化，未合入候选。

预先将未修改的基线 DLL 保存到 `build/perf-cpu/8a1d0b5.dll`。使用未创建过的输出目录。

```powershell
python tools/perf/run_ab.py --base build/perf-cpu/8a1d0b5.dll --candidate build/perf-cpu/Release/lw_openocr.dll --mode full --threads 8 --warmup 1 --iterations 3 --rounds 4 --output build/next-5 build/page/page.ppm
python tools/perf/run_ab.py --base build/perf-cpu/8a1d0b5.dll --candidate build/perf-cpu/Release/lw_openocr.dll --mode full --threads 4 --warmup 0 --iterations 2 --rounds 2 --output build/next-5w4 build/page/page.ppm
$pages=(Get-ChildItem build/perf-input/page-*.ppm).FullName
python tools/perf/run_ab.py --base build/perf-cpu/8a1d0b5.dll --candidate build/perf-cpu/Release/lw_openocr.dll --mode full --threads 8 --warmup 0 --iterations 1 --rounds 2 --interleave --output build/next-5pair $pages
```

20 页（含合成页）共 283 个区域，8 线程逐页交替，首轮总计 33.55 → 30.80 秒，反向轮 33.92 → 31.70 秒。两轮总耗时比 1.080×，逐页两轮速度比取中位数后 20/20 页加快。逐项核对文本、分数、多边形和四边形一致。这是回归一致性检查，不代表有人工标注的识别准确率。

首次多页测试与 CTest 重叠。单独整批执行时，基线两轮 35.76 和 58.94 秒，时序波动明显。新增 `--interleave` 选项，让两个独立进程分别保持模型，每页串行测量，逐页及逐轮交换顺序，以缩短同一页两次测量的间隔。两进程同时驻留时系统内存总需求更高，表中单图内存沿用原有独立进程测法。

## 2026-12-16 | AVX2 Softmax 与 SwiGLU

基线 `03c8dd6`，候选 DLL SHA-256 `5836e8c68d9520e3afa2b3bb69c94a6989160807ec0abb5a75847445f1eaadae`。本地 Ryzen 7 7735H，Windows x64、MSVC 19.40、Release、CPU AUTO、8 线程。模型、预处理、字典、归约顺序未变。

### 数值校验

- Windows x64 MSVC 静态 CRT、AVX2、就近舍入下，每批四个 FP32 指数输入在 FP64 中做范围缩减，在半个 ln(2) 的区间上用十次多项式求值并恢复指数。结果接近 FP32 舍入中点（距离小于 1/512 ULP）时，整组回到原有 expf。非有限值、绝对值大于 80 的输入和尾项同样回退。其他工具链继续使用标准库。
- `rec_tests.exe --exhaustive-exp` 对 [-80,80] 的 2,235,564,034 个 FP32 位模式逐一对比本机 CRT，包含两种零。每个输入与三个零组队，避免相邻输入触发整组回退而掩盖差异。实测零差异。这只验证了当前工具链、机器和舍入模式。Windows Release 的 CTest 增加 `avx_exp_crt_parity`，不支持该实现时跳过。
- GELU 保留原有 erf。抽查显示直接用双精度 erf 再转回 FP32 无法复现原有输出。未启用 fast-math、FMA 或模型近似。

### 复测

基线库应从未修改的 03c8dd6 Release 构建保存。两进程预载后串行轮流执行，每页交换先后，第二轮反向，每个进程计时前执行一次冷调用。使用未创建过的输出目录。

```powershell
cmake --build build/perf-cpu --config Release --parallel
ctest --test-dir build/perf-cpu -C Release --output-on-failure
$sample=@('build/page/page.ppm')*6
python tools/perf/run_ab.py --base build/perf-cpu/03c8dd6.dll --candidate build/perf-cpu/Release/lw_openocr.dll --mode full --interleave --threads 8 --warmup 0 --iterations 1 --rounds 2 --output build/math-2 $sample
$pages=(Get-ChildItem build/perf-input/page-*.ppm).FullName
python tools/perf/run_ab.py --base build/perf-cpu/03c8dd6.dll --candidate build/perf-cpu/Release/lw_openocr.dll --mode full --interleave --threads 8 --warmup 0 --iterations 1 --rounds 2 --output build/math-pages $pages
```

同一商品页的 12 对样本有 9 对加快，配对速度比中位数 1.048×，范围 0.554～1.091×。实际累计时间 32.24 → 32.81 秒。单页时间在测试过程中发生明显波动，不能据此判断单页吞吐稳定改善。

20 页回归集含合成页，8 线程，40 次逐页配对有 36 次加快。逐页两轮速度比取中位数后 19/20 页加快，page-00 为 0.952×。首轮总耗时 61.29 → 57.52 秒，反向轮 58.20 → 56.45 秒，两轮合计 119.50 → 113.97 秒（缩短 4.62%）。两轮峰值工作集平均 399.4 → 398.3 MiB，结束时私有内存平均 180.5 → 184.5 MiB。283 条结果的文字、分数和坐标逐项一致。该检查验证输出一致性，未重新测量真实标注上的 CER。

## 2026-12-17 | REC AVX2 八查询并行

基线 939c2dc。QK 改为按 key 连续存放 8 个查询分数，K/V 均按行复制。Softmax 每次更新 8 个独立最大值和两组四路 FP64 累加器，保持每个查询的 key 顺序和除法，PV 从相同布局读取。复用原有 72n 浮点工作区。原生单测覆盖 8、24、120、128、544、640 个 token，逐值对照点积、概率和输出。

Windows x64 Release，8 线程。20 页含合成图，每页交替执行两个驻留进程，第二轮交换先后。283 条结果逐项一致（文字、分数、坐标）。第一轮 56.232 → 55.509 秒，第二轮 56.706 → 56.932 秒。40 对里 22 对加快，总耗时 112.938 → 112.441 秒，缩短 0.44%，不足以确认整图稳定提速。两轮平均峰值工作集 399.7 → 398.1 MiB。page-01 两次均无文字，只有 DET，速度比从 2.02× 变为 0.46×。全部页面均计入。DET 阶段合计 61.42 → 62.14 秒，下一轮优先分析 DET 热层。

另用原有 trace 库和新 trace 库按旧新新旧各测商品页两次。跨线程累计均值 Softmax 1238.8 → 967.8 ms，QK 429.5 → 453.7 ms，Attention 合计 2149.8 → 1878.8 ms。REC 墙钟均值 880.6 → 823.4 ms。插桩数据仅用于定位热点。未测新标注 CER，未运行远端 CI，未重新打包。

本地 CTest 13/13 通过，110.18 秒。复测命令如下，输出目录需未创建。

```powershell
cmake --build build/perf-cpu --config Release --parallel
$pages=(Get-ChildItem build/perf-input/page-*.ppm).FullName;python tools/perf/run_ab.py --base build/perf-cpu/939c2dc.dll --candidate build/perf-cpu/Release/lw_openocr.dll --mode full --interleave --threads 8 --warmup 0 --iterations 1 --rounds 2 --output build/att-pair $pages;
cmake --build build/trace --config Release --target lw_openocr --parallel
ctest --test-dir build/perf-cpu -C Release --output-on-failure
```

## 2026-12-17 | DET 重复窗口复用与宽投影分块

基线为上一轮含八查询 Attention 的本地 DLL（SHA-256 前缀 5b2f791b55），候选 44aba4933d。AVX2 普通卷积在同一线程内检查相邻窗口的全部输入位模式，仅当整组窗口与前一窗口完全相同时复制结果。排除边界、拼接输入和可变形卷积。512 通道及以上的投影按 128 个通道顺序累加，两个权重面板合计 8 KiB。单测增加 512、1024、1031 通道切片和跨 48 行分块的逐值比较。

Windows x64 Release，8 线程，20 页含合成图，两个常驻进程逐页交替并在第二轮交换先后。第一轮整图 54.828 → 52.398 秒，第二轮 46.114 → 44.578 秒。合计 100.943 → 96.976 秒（缩短 3.93%，28/40 对加快），DET 57.045 → 52.901 秒（缩短 7.27%，37/40 对加快）。去掉没有检测结果的 page-01 后，整图缩短 3.27%，DET 缩短 6.24%。峰值工作集两轮平均 398.4 → 398.8 MiB，结束私有内存 184.8 → 182.5 MiB。283 条结果的文本、坐标和分数逐项一致。没有重新测量 CER。

商品页旧新新旧插桩诊断，conv 墙钟均值 503.3 → 465.7 ms，det.slice 190.4 → 189.8 ms。两项改动联合测量，无法确认单独分块收益。后续应在纹理密集图片上拆分验证。trace 单独构建时有 MSVC C4530 警告，原因是插桩命令覆盖了 /EHsc。已恢复该选项并重新构建诊断库，以上插桩数据来自修正前，Release 测试始终启用 /EHsc。未运行远端 CI 或重新打包。

本地 CTest 13/13 通过，93.66 秒。先保存上一轮 Release DLL 为 att.dll，再构建候选。输出目录需未创建。

```powershell
cmake --build build/perf-cpu --config Release --parallel
$pages=(Get-ChildItem build/perf-input/page-*.ppm).FullName
python tools/perf/run_ab.py --base build/perf-cpu/att.dll --candidate build/perf-cpu/Release/lw_openocr.dll --mode full --interleave --threads 8 --warmup 0 --iterations 1 --rounds 2 --output build/det-pair $pages;
cmake --build build/trace --config Release --target lw_openocr --parallel
ctest --test-dir build/perf-cpu -C Release --output-on-failure
```
