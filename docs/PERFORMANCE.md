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

## 2026-12-17 | x64 Strict FP32 与 Fast FP32 实验

### 配对基准

Windows 10 19045，Ryzen 7 7735H，VS 2022 MSVC 19.40，Release x64，8 线程，CPU AUTO，完整 DET + CTC。沿用官方权重、字符表和分辨率。所有历史 DLL 的 SHA-256 均在启动前核对。v1.0.0 指向 9b178f3。使用 tools/perf/fixtures.py 的 20 页（含空白页和合成页），每轮两个模型进程同时驻留、串行执行。各进程首图冷调用一次不计入，逐页各测一次，交替先后，第二轮交换次序。以下各行独立采样，不能把不同行的绝对时间直接相除。耗时为 40 次生产 C ABI 调用的累计秒数，峰值工作集为两轮进程峰值的均值。

| 配对 | 前 → 后 s | DET s | 累计速度比 | 逐对速度比中位数 | 加快次数 | 峰值 WS MiB |
|---|---:|---:|---:|---:|---:|---:|
| v1.0.0 → cbed610 | 105.169 → 76.849 | 61.105 → 40.550 | 1.369× | 1.340× | 40/40 | 531.2 → 398.4 |
| cf37a65 → cbed610 | 107.337 → 79.104 | 60.704 → 41.549 | 1.357× | 1.343× | 40/40 | 446.4 → 397.8 |
| Strict → Fast | 62.449 → 56.575 | 34.258 → 30.612 | 1.104× | 1.104× | 40/40 | 398.8 → 398.9 |
| Strict → 强制双行 | 60.759 → 67.770 | 33.398 → 33.541 | 0.897× | 0.919× | 5/40 | 398.5 → 399.7 |
| Strict → 按负载双行 | 66.858 → 67.445 | 36.231 → 36.340 | 0.991× | 0.990× | 17/40 | 399.3 → 398.0 |

历史两组每轮 283 条记录的内容、分数、顺序、坐标逐项一致。Fast 20 页中 19 页存在分数或坐标差异，两轮文本均一致。Fast 每个 DLL 内部重复输出仍必须完全相同。结束私有内存 Strict 180.45 MiB、Fast 182.21 MiB。Fast 只在单独构建中启用，未改变公开 ABI 和默认选项。实验结果受本机负载和频率影响，不推断生产 p95。

### 真实收据

取 [ICDAR 2019 SROIE 标注数据镜像](https://github.com/zzzDavid/ICDAR-2019-SROIE/tree/27be4271b251c256f695acbade9a801bffe85994/data) 编号 000–023，校验 Git blob 哈希后转 RGB PPM，图片与标注仅留在忽略目录。该子集主要是英文和数字，属于公开训练数据的开发评估，未作独立中文测试集。未使用任何模型预测填充标注。

每页用真实 14 点预测多边形对标注四边形算 IoU，阈值 0.5。优先最大化一对一匹配数，再最大化总 IoU。端到端 CER 用匹配文本编辑距离、漏检字符删除数和多检字符插入数之和除以标注字符数，不受结果排序影响。整行准确率用完全一致的匹配框数除以全部标注框数。原文保留大小写、空格、标点，另列 casefold 统计。

| 24 张收据，单轮交替 | Strict | Fast |
|---|---:|---:|
| 总耗时 | 70.920 s | 66.652 s |
| 峰值 WS | 498.9 MiB | 497.4 MiB |
| 标注 / 检出 / 匹配 | 1430 / 1503 / 1316 | 1430 / 1503 / 1316 |
| 匹配框平均 IoU | 0.830222 | 0.830222 |
| 漏检 IoU 计 0 的均值 | 0.764036 | 0.764036 |
| 原文 CER | 4792/15060 = 31.82% | 31.82% |
| 原文整行准确率 | 846/1430 = 59.16% | 59.16% |
| casefold CER | 2372/15060 = 15.75% | 15.75% |
| casefold 整行准确率 | 1087/1430 = 76.01% | 76.01% |

Fast 21/24 页加快，累计速度比 1.064×，逐页中位数 1.078×。共同匹配标注上的 REC 置信度绝对差均值 0.00000567、最大 0.000573，DET 均值 0.00000102、最大 0.0000268。对全部预测再做一次跨版本空间匹配，1503 个框无增删、文本相同，最小 IoU 0.999993，最大 REC 分差 0.003856。Strict 在该集合与 cbed610 逐项一致。单轮和单一语种分布不足以支持默认切换，需要补充独立中文、长行、密集页、业务阈值和更多 CPU 复测。

### 计算路径

- Strict 使用显式分离的 FP32 乘加。Fast 要求 AVX2、FMA 和 OS 向量状态支持，缺少 FMA 时 AUTO 回退 SSE2，显式 AVX2 请求失败。仅对 SIMD 内核显式使用 FMA，包括 6×16 GEMM、分段投影、深度卷积、检测头、QK、PV 和归一化。普通 DET 六行块在寄存器中完成卷积、BN、可选 ReLU 后写回。没有全局 fast-math。首次 Fast 的尾块仍使用分离乘加，导致 1/4 线程结果不同，已对齐 avx_bn 和融合路径的舍入方式并重测。表中只列修复后的 Fast。
- REC 合批单独开关，限 AVX2 CPU CTC、同一逻辑批、完全同尺寸、micro_batch ≥ 2。两图分别预处理和执行 stem，合并 token 做线性投影、MLP、CTC 大词表投影。深度卷积和下采样重置空间边界，RoPE 位置重启，QK、Softmax、PV 和 CTC 解码各自独立。10×28、8×32、8×160 的两种不同特征交换顺序逐项比较全部 logits。强制配对加剧尾部等待的风险，调度实验按 token 数和平方项估算各线程队列负载，任务少于线程数或预计最慢线程变慢时用单行。估算权重为启发式，非硬件标定。另测同图复制 16 行的 CTC，双行两轮速度比分别为 0.743× 和 1.248×，方向相反，无稳定收益。
- 商品页独立 trace 的 stages_2.blocks.2 和 blocks.1 的 aggregation.0 分段投影分别 56.7 和 50.4 ms，stages_1 聚合 40.2 ms，stages_1 DCN 35.4 ms。Fast 直接覆盖这些聚合的宽投影内核。墙钟为同层事件并集，嵌套项不可相加。
- 单独的 attention_experiment 在 Strict 模式做 7 轮交替微基准。65536 个正态输入的 GELU 插值表速度比 1.848×，最大绝对差 2.83e-7。64-key 分块的 Online Softmax 原型复用 AVX2 QK，标量加权累加，长度 128/280/640/1280 速度比 0.291/0.288/0.292/0.289×，最大绝对差不超过 1.94e-7。只代表该原型，不能推广到向量化的在线算法。两种原型均未接入 DLL。

### 重复窗口

独立计时比较关闭与开启复用的 Strict DET。每轮冷调用后每页预热 1 次，测 3 次取中位数，共 2 轮。命中率来自另一次插桩构建，按输出位置加权，分母仅含通过边界条件、参与逐字节检查的 3,735,364 个位置。随机纹理为固定种子的合成压力图。

| 输入 | 命中数 | 命中率 | 两轮关闭/开启速度比 |
|---|---:|---:|---:|
| 512×512 白页 | 3,065,194 | 82.06% | 1.203× / 1.208× |
| 1600×1600 随机 RGB | 0 | 0% | 0.981× / 0.982× |
| 500×500 商品页 | 1,171,432 | 31.36% | 1.021× / 1.025× |

保留原策略。零命中时有检查成本，后续再验证按层采样关闭是否值得。


### 本轮复测方法

独立 build 子目录，全部开关默认 OFF。历史库由各自提交的原始 Release 构建保存，路径见命令。计时前确认输出目录尚不存在。run_ab 默认要求两个版本逐项一致；仅 Fast 的诊断运行显式使用 --diagnose-rounding，将差异写入 differences.json，并继续核对两边的模型配置、输入与各自重复输出。诊断执行成功不代表精度验收。

```powershell
python tools/model/verify.py --runtime-only --full --ar
cmake -S . -B build/perf-cpu -G "Visual Studio 17 2022" -A x64 -DLWOCR_ENABLE_VULKAN=OFF
cmake -S . -B build/fast -G "Visual Studio 17 2022" -A x64 -DLWOCR_FAST_FP32=ON
cmake -S . -B build/pair -G "Visual Studio 17 2022" -A x64 -DLWOCR_REC_PAIR=ON
cmake -S . -B build/forced -G "Visual Studio 17 2022" -A x64 -DLWOCR_REC_PAIR=ON -DLWOCR_FORCE_PAIR=ON
cmake -S . -B build/plain -G "Visual Studio 17 2022" -A x64 -DLWOCR_DISABLE_WINDOW_REUSE=ON
foreach($dir in 'perf-cpu','fast','pair','forced','plain'){
  cmake --build build/$dir --config Release --parallel
  if($LASTEXITCODE){exit 1}
}
cmake --build build/perf-cpu --config Release --target attention_experiment
build/perf-cpu/Release/attention_experiment.exe
ctest --test-dir build/perf-cpu -C Release --output-on-failure
ctest --test-dir build/fast -C Release --output-on-failure
ctest --test-dir build/pair -C Release -R 'pair_isolation|rec_boundaries|full_page_parity' --output-on-failure

$strict='build/perf-cpu/Release/lw_openocr.dll'
$fast='build/fast/Release/lw_openocr.dll'
$pair='build/pair/Release/lw_openocr.dll'
$old='build/perf-cpu/cbed610.dll'
$pages=(Get-ChildItem build/perf-input/page-*.ppm).FullName
$opts='--mode','full','--interleave','--threads','8','--warmup','0','--iterations','1','--rounds','2'
python tools/perf/run_ab.py @opts --base build/perf-base/Release/lw_openocr.dll --candidate $old --output build/hist-v1 $pages
python tools/perf/run_ab.py @opts --base build/perf-cpu/cf37a65.dll --candidate $old --output build/hist-cf37a65 $pages
python tools/perf/run_ab.py @opts --base $strict --candidate $fast --diagnose-rounding --output build/end-fast $pages
python tools/perf/run_ab.py @opts --base $strict --candidate $pair --output build/end-pair $pages
python tools/perf/run_ab.py @opts --base $strict --candidate build/forced/Release/lw_openocr.dll --output build/check-pair $pages
python tools/perf/run_ab.py --base $strict --candidate $pair --threads 8 --mode ctc --batch 16 --interleave --rounds 2 --warmup 1 --iterations 3 --output build/same16 build/perf-input/normal.ppm

python -c "import random,pathlib; pathlib.Path('build/texture.ppm').write_bytes(b'P6\n1600 1600\n255\n'+random.Random(372).randbytes(1600*1600*3))"
python tools/perf/run_ab.py --base build/plain/Release/lw_openocr.dll --candidate $strict --mode det --threads 8 --interleave --rounds 2 --warmup 1 --iterations 3 --output build/window-test build/perf-input/page-01.ppm build/texture.ppm build/page/page.ppm
# Follow the trace build instructions above, use --mode det and inspect windows per layer.
# Optional evaluation dependencies: Pillow, scipy, numpy, shapely>=2.
python tools/perf/prepare_receipts.py build/sroie --pages 24
$receipts=(Get-ChildItem build/sroie/*.ppm).FullName
python tools/perf/run_ab.py --base $strict --candidate $fast --mode full --threads 8 --interleave --rounds 1 --warmup 0 --iterations 1 --diagnose-rounding --output build/final-real $receipts
python tools/perf/score_receipts.py build/final-real/0-base.json build/final-real/0-candidate.json build/sroie
python tools/perf/test_score_receipts.py
```

历史 DLL 哈希前缀依次为 3ca7335331bc、441c050bde7a、44aba4933dae。最终 Strict 与 Fast 分别为 43facd879fe9 和 6967a8c0083e。强制双行实测使用加入自适应逻辑前的实验构建，窗口实验使用加入调度器前的 Strict。原始 JSON 保存于本机 build 下，不纳入 Git。

ABI 测试中 Fast AVX2 与强制标量的置信度绝对差为 3.73e-8。仅该跨指令集的 Fast 比较使用与 REC parity 相同的 1e-5 绝对容差，文本仍须相同。Strict 和同指令集跨线程仍要求分数精确一致。此容差只用于该 ABI 用例，不代表收据数据的最大偏差。

## 2026-12-17 | DET 二维分块、动态调度与 REC Softmax

基线为上一节 Fast DLL 6967a8c0083e。下列实验开关默认均关闭。工作机、模型、8 线程和输入沿用上一节。计时均使用未插桩 Release。不要把两次独立配对的速度比相乘。

- LWOCR_DET_BLOCKED 在 AVX2 多线程执行中将大聚合层按每 192 行、至少 64 输出通道分块，以 16 通道为单位分配列。保留输入通道的累加次序，每次处理 6 行，末尾用 4/2/1 行收尾。普通及可变形大卷积按 24 像素组动态领取任务，保留每线程私有 patch。窗口复用不跨任务边界。
- 分步预实验（DET，2 轮配对）中，单独二维切分对原 Fast 在 page-00/07/18 六次速度比 1.012–1.023×；加入动态调度后对单独切分在这三页及 texture.ppm 八次速度比 1.004–1.032×。这是合并模板前的实验 DLL。
- 新增 summarize_trace.py 的 det_balance。occupancy = 各 lane 的 worker 区间总长 / (parallel 墙钟 × 配置线程数)，包含调用者，不代表硬件利用率。mean_tail_ms 是每次派发中各参与线程距最晚结束的平均时间，再按层累加，不是可直接节约的时间。商品页单次插桩（两项开关均指 DET 分块与 Fast FP32，未开新 Softmax）中，conv、det.slice、dcn 占用分别为 86.5%、96.2%、96.4%，累计平均尾差为 45.95、4.90、1.44 ms。REC 旧 trace 的跨行占用 91%–96%，后续更应关注计算核。
- LWOCR_FAST_SOFTMAX 仅允许与 Fast FP32 同时编译。AVX2 八查询注意力在减去各自峰值后按分拆的 ln(2) 归约，用八阶多项式和 FMA 计算指数，合并指数与 FP64 分母累加，FP64 取倒数后相乘。超出 [-80,0] 的向量回退 std::exp。仅此实验允许概率近似，未改公共 exp、SwiGLU 或默认 Attention。单元测试逐查询核对概率、归一化、PV 和写入边界，QK 保留精确比较。

| 20 页，2 轮 | Fast → 候选累计 s | DET s | 累计速度比 | 逐对中位数 | 加快次数 | 峰值 WS MiB |
|---|---:|---:|---:|---:|---:|---:|
| DET 分块+调度 e4b5d7499bb3 | 69.194 → 67.737 | 36.666 → 35.166 | 1.022× | 1.022× | 37/40 | 398.41 → 398.46 |
| 上述组合再开 Softmax bbe77c25ae5e | 83.355 → 76.884 | 44.584 → 41.791 | 1.084× | 1.073× | 39/40 | 399.19 → 398.21 |

第一组逐项完全相同。第二组 24/40 对有数值差异，文本一致。第二组 Fast 两轮分别为 34.96、48.39 秒，有明显波动，最后一对速度比 1.53×。不能把组合结果全部归因于 Softmax。

直接配对上一节 Strict 43facd879fe9 和组合候选 bbe77c25ae5e，20 页两轮 61.792 → 51.979 s，DET 33.857 → 27.920 s，累计 1.189×（耗时下降 15.88%），逐对中位数 1.188×，40/40 加快，峰值工作集 398.71 → 399.21 MiB。38/40 对有数值差异，0 对文本变化。Strict 使用本轮修改前保存的 DLL，后续默认构建回归单独执行。

24 张 SROIE 收据单轮，上一节 Fast → 组合候选 77.991 → 71.694 s，累计 1.088×，中位数 1.082×，24/24 加快，峰值工作集 496.66 → 494.61 MiB。1,503 个预测一一对应，框 IoU 全为 1，文字相同，最大 REC 分差 5.61e-6 以内。另对上一节 Strict 原始结果离线比对（不跨轮比较时间），所有预测的最小 IoU 0.999993，最大 REC 分差 0.003851 以内，文本相同。三者原文 CER 4792/15060、整行 846/1430、标注匹配 1316/1430、匹配 IoU 0.830222。数据覆盖有限，置信度阈值附近仍可能改变业务结果。保持默认关闭。

复测命令沿用前节输入、$strict、$fast、$opts、$pages、$receipts。先保存上一节 DLL，使用空输出目录。

```powershell
foreach($dir in 'tiles','soft'){
  $enable=if($dir -eq 'soft'){'ON'}else{'OFF'}
  cmake -S . -B build/$dir -G "Visual Studio 17 2022" -A x64 -DLWOCR_ENABLE_VULKAN=OFF -DLWOCR_FAST_FP32=ON -DLWOCR_DET_BLOCKED=ON "-DLWOCR_FAST_SOFTMAX=$enable"
  cmake --build build/$dir --config Release --parallel
  ctest --test-dir build/$dir -C Release --output-on-failure
}
$soft='build/soft/Release/lw_openocr.dll'
python tools/perf/run_ab.py @opts --base $fast --candidate build/tiles/Release/lw_openocr.dll --output build/tiles-full $pages
python tools/perf/run_ab.py @opts --base $fast --candidate $soft --diagnose-rounding --output build/soft-full $pages
python tools/perf/run_ab.py @opts --base $strict --candidate $soft --diagnose-rounding --output build/strict-soft $pages
python tools/perf/run_ab.py --base $fast --candidate $soft --threads 8 --mode full --interleave --rounds 1 --warmup 0 --iterations 1 --diagnose-rounding --output build/soft-real $receipts
python tools/perf/score_receipts.py build/soft-real/0-base.json build/soft-real/0-candidate.json build/sroie
python tools/perf/score_receipts.py build/final-real/0-base.json build/soft-real/0-candidate.json build/sroie
python tools/perf/test_trace_balance.py
```

## 2026-12-17 | 整图执行路径联调

比较对象固定为上一轮 WinForms 体验包中的 bbe77c25ae5e（Fast FP32 + DET_BLOCKED + FAST_SOFTMAX），没有改动模型、字符表、分辨率、ABI 或发行默认值。以同机 8 线程 full CTC 的逐页交替结果决定去留。20 页两轮，SROIE 24 页一轮，冷调用一次，warmup 0，iterations 1。不同记录的绝对时间不能横向相除。

### 依据与改动

- 本地 lw.PPOCR.C 3715c0e 的 avx2_nhwc_pointwise.c、avx2_nhwc_dense.c 和 ocr.c 采用输出通道分块、激活与残差后处理及分行调度。OpenOCR 已按官方形状分组，因此保留本项目的输入和行顺序。另参考 [PaddleOCR 按宽高比排序](https://github.com/PaddlePaddle/PaddleOCR/blob/main/tools/infer/predict_rec.py)、[oneDNN x64 BRGEMM 分块与后处理](https://github.com/uxlfoundation/oneDNN/blob/main/src/cpu/x64/brgemm/brgemm.hpp)、[TorchInductor 的线程与缓存分块配置](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/config.py)、[ggml 的门控投影融合](https://github.com/ggml-org/ggml/releases)。未链接额外推理库，未移植低精度或 GPU 内核。
- LWOCR_STREAM_FFN 在 18 个局部及全局编码块按 48 个 token、128 个隐藏通道执行两侧投影。每个线程只保留 gate、value 和回投部分和，最大有效暂存 120 KiB，按原通道顺序累加。批内不跨图共享 Attention。此值不包含模型、QKV、分配器保留容量及其他工作区。
- LWOCR_STREAM_DET 为大 1×1、适配器展开和 stage 2 残差投影共享一个动态队列实现，每个任务写独立矩形，24 KiB 局部缓冲。相同输入行须逐字节相等才能复用。先完成投影和归一化，再写回并加残差，避免物化部分整图张量。profile 增加 det.residual_projection。
- 另外试验过 GELU 三次 Hermite 插值及 SwiGLU 的指数变换。两种近似组合在 page-11 第 12 行产生 1.371e-5 REC 分差，恢复原 SwiGLU 后仍为 1.639e-5。虽然文本相同，未达到本轮 1e-5 诊断目标，两种近似均从源码移除。前期候选的 13 项 CTest 通过不能替代逐框比较。新工具 check_rec_rounding.py 只允许指定范围的 REC 置信度差，其余字段必须一致，拒绝输入、检测、文字、顺序、ISA 或配置变化。

| 相对体验包，候选版本 | 20 页累计比 | 收据累计比 | 结论 |
|---|---:|---:|---|
| 7450f3d2909e FFN + 两种近似 | 1.036× | 1.043× | 数值超标 |
| 4f71aa0745b5 再加入 DET | 1.032× | 1.089× | 数值超标 |
| 612802e37bf6 恢复 SwiGLU | 1.062× | 1.071× | 数值超标 |

部分早期收据测试与其他版本的构建重叠，仅作诊断。最终组合单独运行，使用 run_ab.py 的默认逐项精确比较，不启用 --diagnose-rounding。

### 最终候选 0a119729fe24（原始激活）

| 数据集 | 体验版 → 候选累计秒 | DET 秒 | 累计比 | 逐对中位数 | 加快 | 峰值 WS MiB | 结束私有 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20 页两轮 | 63.554 → 62.742 | 34.289 → 33.515 | 1.013× | 1.008× | 32/40 | 399.09 → 398.07 | 181.39 → 183.18 |
| 24 张收据 | 64.858 → 62.934 | 17.094 → 15.937 | 1.031× | 1.032× | 22/24 | 502.30 → 498.21 | 263.54 → 284.04 |

全部结果逐项一致，收据 1,503 条预测置信度最大差为 0，匹配标注 1316/1430，匹配平均 IoU 0.830222，原文 CER 31.82%，整行 59.16%。20 页的 0.812 秒收益中，DET 减少约 0.774 秒。收据的非 DET 时间从 47.764 降至 46.997 秒，仍占候选总耗时约 75%。跨行线程耗时有重叠，不能直接相加。峰值 WS 降低不代表私有内存减少，需跟踪线程局部缓冲保留和分配器行为。单机结果幅度小，尚不足以推广为默认配置。
### 复测

保留体验包 DLL 于 build/soft/Release，使用新输出目录，输入生成及锁定方式沿用前文。只对比 full CTC；AR 跑了功能回归，未做独立计时。

```powershell
cmake -S . -B build/ordered -G "Visual Studio 17 2022" -A x64 -DLWOCR_ENABLE_VULKAN=OFF -DLWOCR_DET_BLOCKED=ON -DLWOCR_FAST_FP32=ON -DLWOCR_FAST_SOFTMAX=ON -DLWOCR_STREAM_FFN=ON -DLWOCR_STREAM_DET=ON
cmake --build build/ordered --config Release --parallel
ctest --test-dir build/ordered -C Release --output-on-failure
$base='build/soft/Release/lw_openocr.dll'
$candidate='build/ordered/Release/lw_openocr.dll'
$pages=(Get-ChildItem build/perf-input/page-*.ppm).FullName
$receipts=(Get-ChildItem build/sroie/*.ppm).FullName
$opts='--mode','full','--threads','8','--warmup','0','--iterations','1','--interleave'
python tools/perf/run_ab.py @opts --base $base --candidate $candidate --rounds 2 --output build/ordered-full $pages
python tools/perf/run_ab.py @opts --base $base --candidate $candidate --rounds 1 --output build/ordered-real $receipts
python tools/perf/check_rec_rounding.py build/ordered-real/0-base.json build/ordered-real/0-candidate.json --max-delta 0
python tools/perf/score_receipts.py build/ordered-real/0-base.json build/ordered-real/0-candidate.json build/sroie
python tools/perf/test_rec_rounding.py
```

## 2026-12-17 | Vulkan 整图 A/B

同机 Release x64，基线 8a42f3b 构建后保存 DLL 为 build/vkbench/baseline.dll。使用 python tests/parity/vulkan.py --dll <DLL> --index <GPU> --modes 35 --repeat 5，依次运行基线、候选、候选、基线。500×500 样例，16 行。每个模式丢弃第一次，取后四次整图总耗时中位数，再对两轮中位数取平均。调度数为单次推理。

| GPU | 模式 | 基线 ms | 融合 ms | 延迟下降 | 调度数 |
|---|---|---:|---:|---:|---:|
| RTX 4060 Laptop | CTC | 351.74 | 339.59 | 3.5% | 4036 → 3378 |
| RTX 4060 Laptop | AR | 468.36 | 446.47 | 4.7% | 12268 → 9954 |
| AMD Radeon(TM) Graphics | CTC | 1033.74 | 989.44 | 4.3% | 4036 → 3378 |
| AMD Radeon(TM) Graphics | AR | 1357.33 | 1304.08 | 3.9% | 12268 → 9954 |

两轮各配置均通过参考文本、分数和几何检查。计时后补齐单行带偏置或 BN 的分派条件，重新编译并在两卡运行五模式回归，未重复完整 A/B。单图结果不能推断多页吞吐或显存收益。

## 2026-12-17 | Vulkan 窄通道分块

- 在上一轮融合基础上新增 Narrow，16～32 输出通道的对齐投影采用 32×32，其他宽投影保持 64×64。共享 projection.glsl，检测头两次 ReLU 在写回时执行。
- cmake --build build/vkbench --config Release --parallel --target lw_openocr 成功。python tests/parity/vulkan.py --dll build/vkbench/Release/lw_openocr.dll --repeat 2 --index 1 和 --index 0 均通过五模式。git diff --check 通过。
- 同机交替对照相对上一轮整图延迟降低 1.6%～3.9%。未保留核显回退的插值融合或收益不稳定的 RGB 首层。未测多页、显存及其他驱动。下一步用 Vulkan timestamp 区分检测计算、传输和等待。

沿用前一节 500×500 单图、两轮反向配对和中位数统计方法，基线改为上轮融合 DLL（build/vkbench/fused.dll），本轮日志为 build/vkbench/final-*.log。不同轮次机器状态有波动，勿直接跨表相减。

| GPU | 模式 | 上轮复测 ms | 本轮 ms | 耗时下降 |
|---|---|---:|---:|---:|
| RTX 4060 Laptop | CTC | 336.80 | 330.66 | 1.8% |
| RTX 4060 Laptop | AR | 441.10 | 434.26 | 1.6% |
| AMD Radeon(TM) Graphics | CTC | 1099.58 | 1056.79 | 3.9% |
| AMD Radeon(TM) Graphics | AR | 1416.96 | 1380.70 | 2.6% |

RTX CTC 第一轮 333.48 → 333.875 ms，第二轮 340.125 → 327.44 ms。单图两轮不足以确认稳定收益。每次 CTC / AR 调度分别为 3376 / 9952。

## 2026-12-17 | Vulkan 检测候选压缩与输入提交合并

- 输入通过同一命令缓冲区复制并计算，去掉每张图及每行 REC 输入的一次独立队列提交与 Fence 等待。模型加载不变。
- Compact 按有效内容区域过滤，任一 logit 小于 -1.39 时 sigmoid 必低于 0.2。保留原始 FP32 值，由 CPU 计算分数、按分数降序和像素索引升序排序、取前 2000、重建多边形并执行 NMS。正常回读 278532 字节，原为 10240000 字节。超过 4096 条时另行回读全图，不截断。
- cmake --build build/vkbench --config Release --parallel --target lw_openocr 成功。临时将容量设为 1，RTX 4060 上 --index 1 --modes 23 --repeat 1 通过，已恢复 4096 并重编。首次 CPU 检测为 0 行，修正 Arena 存储访问后 python tests/parity/vulkan.py --dll build/vkbench/Release/lw_openocr.dll --cpu --modes 235 --repeat 1 通过。
- 同一脚本 --index 1 和 --index 0 各 --repeat 2 五模式通过，git diff --check 通过。相对 a66e316，独显整图 CTC / AR 耗时下降 17.0% / 13.3%，核显 9.9% / 1.9%。未测大语料、显存或纯 CPU 构建，下一步测试跨行批处理与分阶段 GPU 时间。

500×500 样例、16 行，tests/parity/vulkan.py --modes 35 --repeat 5，基线 build/vkbench/a66e316.dll，候选 build/vkbench/Release/lw_openocr.dll。按基线、候选、候选、基线顺序独立运行。丢弃每模式首轮后取中位数，再平均两轮。日志 build/vkbench/compact-*.log。

| GPU | 模式 | 基线 ms | 候选 ms | 候选两轮 ms |
|---|---|---:|---:|---|
| RTX 4060 Laptop | CTC | 330.35 | 274.15 | 273.05 / 275.26 |
| RTX 4060 Laptop | AR | 434.27 | 376.62 | 375.98 / 377.26 |
| AMD Radeon(TM) Graphics | CTC | 1075.84 | 969.30 | 1026.36 / 912.25 |
| AMD Radeon(TM) Graphics | AR | 1406.38 | 1379.23 | 1398.27 / 1360.20 |

核显波动较大。数据反映组合改动，不单独归因于回传或同步。

## 2026-12-17 | Vulkan 双行 CTC

- micro_batch >= 2 时组合同尺寸 CTC 行。矩阵投影共用一次调度，空间卷积、RoPE、池化和 CTC 去重独立。Tile 按 (line, head) 隔离 QKV、分数及输出，按行数缩小查询块以保持分数临时区上限。奇数尾行、工作区不足或 micro_batch=1 走单行，AR 保持逐行。
- cmake --build build/vkbench --config Release --parallel --target lw_openocr 成功。python tests/parity/vulkan.py --dll build/vkbench/Release/lw_openocr.dll --repeat 2 分别指定 --index 1 和 --index 0，五模式通过。新增文字与白图正反序、奇数尾行对单行文本和置信度检查。git diff --check 通过。
- 500×500 样例 16 行，--modes 3 --repeat 5，build/vkbench/prepair.dll 为本地上一轮候选（含检测压缩），按基线、候选、候选、基线独立启动，去掉首次后取中位数再平均。日志 build/vkbench/pair-*.log。每图调度 3378 → 2866。尚未评估多页或显存峰值。下一步检验密集文本及长行收益。

| GPU | 基线两轮 ms | 合批两轮 ms | 平均基线 ms | 平均合批 ms | 耗时降低 |
|---|---|---|---:|---:|---:|
| RTX 4060 Laptop | 276.405 / 274.815 | 264.610 / 266.045 | 275.61 | 265.33 | 3.7% |
| AMD Radeon(TM) Graphics | 913.400 / 920.360 | 895.985 / 907.460 | 916.88 | 901.72 | 1.7% |

## 2026-12-17 | CPU 稀疏轮廓回归与 AVX2 Attention 尾块

- 两个单通道分类卷积共用打包面板。按原阈值和排名取最多 2000 个候选后再计算 14 个轮廓系数。AVX2 QK 支持剩余键，最后一个查询块向前滑动，Softmax 不补零。新增 9、15、140 键测试。通用查询转置无稳定收益，已撤掉。
- cmake -S . -B build/cpu-sparse -G "Visual Studio 17 2022" -A x64，cmake --build build/cpu-sparse --config Release --parallel，ctest --test-dir build/cpu-sparse -C Release --output-on-failure 最终通过 13/13。初次编译 lambda 常量维度错误已修复。重建 build/vkbench 并用 tests/parity/vulkan.py --index 1 --modes 3 --repeat 1 验证 16 行。
- 严格 FP32 的 20 页整图逐项一致，均值 1982.59 → 1973.35 ms，下降 0.47%，13 页更快。40×112 单行 128.10 → 107.32 ms，下降 16.22%。整图未达到显著加速。未测 Fast FP32 或其他 CPU。下一步按实际文字行尺寸分布复测并分析宽投影。

基线为本轮前本地工作区构建的 build/cpu-sparse/base.dll（含未提交 Vulkan 相关改动，构建时关闭 Vulkan），候选为同目录 Release/lw_openocr.dll。用 python tools/perf/run_ab.py --interleave 做严格输出对比。整图 --mode full --threads 8 --warmup 0 --iterations 1 --rounds 1，输入 build/perf-input/page-*.ppm，结果 build/cpu-final-full。单行 --mode ctc --threads 1 --warmup 2 --iterations 7 --rounds 2，输入 build/cpu-sparse/ratio3.ppm 为 build/line.ppm 左侧宽高比 3:1 裁片，结果 build/cpu-tail-ctc。两轮中位数分别 130.689 → 107.056 和 125.504 → 107.587 ms。整图波动大，单轮不足以确认稳定提速。

## v1.1.0 Windows x64 CPU compared with v1.0.0

Ryzen 7 7735H, Release FP32, CPU AUTO, v1.0.0 source build (DLL SHA-256 prefix 3ca7335331bc) and cba11aa (9c1e17f1e266). Run tools/perf/run_ab.py with --interleave --rounds 2 --warmup 0 --iterations 1. The separate cold call and model loading are excluded. Each round reverses the order. Memory is the mean process peak working set across rounds.

| Mode | Inputs | Mean ms, old → new | Peak MiB, old → new | Load ms, old → new |
|---|---|---|---|---|
| ctc, 1 thread | line.ppm | 2832.60 → 138.29 | 195.9 → 194.3 | 68 → 113 |
| full, 8 threads | 20 page fixtures | 2322.88 → 1584.45 | 534.3 → 398.1 | 83 → 122 |
| full-ar, 8 threads | page.ppm | 2627.37 → 1909.34 | 588.9 → 412.6 | 132 → 162 |

Full CTC improved in all 40 pairs. The 283 records matched exactly across the 20 pages, including synthetic inputs. This comparison measures output parity, not accuracy against human labels. The single-input results should not be extrapolated to a corpus.

## 2026-12-18 | Windows x64 CPU 检测投影与有效区域

本机 Ryzen 7 7735H，MSVC 19.40，Release，默认 Strict FP32，AUTO 选择 AVX2，8 线程。基线沿用 v1.1.0 发布对比中的 CPU DLL（SHA-256 前缀 `9c1e17f1e266`），候选基于 `337f84f`（DLL 前缀 `327c12172a1a`）。两个常驻进程按页交替，第二轮交换先后。单独的冷调用和加载时间不计入均值，内存为各轮进程峰值工作集的平均值。

| 整图 CTC | 配对加快次数 | 平均整图 ms | 平均 DET ms | 峰值工作集 MiB |
|---|---:|---:|---:|---:|
| 20 页回归集，含合成页，两轮 | 40/40 | 1552.90 → 1423.02（−8.36%） | 857.67 → 737.57 | 398.47 → 398.70 |
| 24 张 SROIE 收据，一轮 | 21/24 | 4908.77 → 4747.64（−3.28%） | 1291.62 → 1062.86 | 501.10 → 498.40 |

回归集两轮均值分别为 1535.29 → 1396.69 和 1570.50 → 1449.35 ms。每轮 283 条预测均逐项相同。收据的 1503 条预测无增删，文字、置信度、多边形、四边形一致。按 1430 条原始标注计，两版 CER 均为 31.82%，整行准确率 59.16%，1316 个匹配框的平均 IoU 为 0.830222。

收据逐页配对速度比中位数为 1.073×。首次 006、016、021 变慢，006 的整图耗时从 4129 ms 增至 6573 ms。独立反序复测这三页两轮，6/6 加快，速度比 1.022×～1.105×。表内保留首次全部数据，复测没有替换任何样本。单轮收据数据波动大，仍需跨机器复核。

### 实现与验证

- 在商品页和 page-19 的临时采样中，部分宽投影的 6 个相邻位置有 62%～69% 的通道同时为零。现在按 128 个通道分块，保留至少一个位置非零的通道索引和原始值。跳过率低于 25% 时使用稠密内核。非有限权重禁用跳过。各输出仍按原始通道顺序累加，最多 6 组位置共用权重，活动通道数组占用 21 KiB 栈空间。
- 检测头仍使用原 1600×1600 输入、400×400 物理步长及相同插值坐标。上采样后第一层只计算内容区和后续两个 3×3 卷积需要的边界，按 12 个位置对齐宽度并限制在 400 以内。另以 page.ppm 左上角裁片测试 DET，长边 500、短边 2、17、136、137、499，横竖各一组，10/10 结果一致。
- 新增稀疏投影对稠密投影的逐值测试，包括全零、部分激活、稠密、分段累加和尾行。Windows Release CTest 13/13 通过。未测试 Fast FP32、其他 CPU 或 Vulkan 性能。

### 复测

使用未创建过的输出目录。基线 DLL 可从 v1.1.0 的默认 CPU 配置构建后单独留存。

```powershell
cmake -S . -B build/cpu-1218 -G "Visual Studio 17 2022" -A x64
cmake --build build/cpu-1218 --config Release --parallel
ctest --test-dir build/cpu-1218 -C Release --output-on-failure
$opts='--base','build/cpu-sparse/Release/lw_openocr.dll','--candidate','build/cpu-1218/Release/lw_openocr.dll','--mode','full','--threads','8','--warmup','0','--iterations','1','--interleave'
$pages=(Get-ChildItem build/perf-input/page-*.ppm).FullName
$receipts=(Get-ChildItem build/sroie/*.ppm).FullName
python tools/perf/run_ab.py @opts --rounds 2 --output build/cpu-1218/full $pages
python tools/perf/run_ab.py @opts --rounds 1 --output build/cpu-1218/real $receipts
python tools/perf/run_ab.py @opts --rounds 2 --output build/cpu-1218/recheck build/sroie/006.ppm build/sroie/016.ppm build/sroie/021.ppm
python tools/perf/check_rec_rounding.py build/cpu-1218/real/0-base.json build/cpu-1218/real/0-candidate.json --max-delta 0
$env:PYTHONPATH=(Resolve-Path build/perf-py).Path
python tools/perf/score_receipts.py build/cpu-1218/real/0-base.json build/cpu-1218/real/0-candidate.json build/sroie
```

## 2026-12-18 | x64 CPU REC 投影和 Attention

基线 `bf452c4`（DLL SHA-256 前缀 `327c12172a1a`），候选 `69516f8cde73`。沿用上一节机器、模型及默认 Strict FP32。未开启 FMA 或近似 Softmax。双进程按页交替，分别驻留模型，第二轮互换先后。下表是两轮的每页墙钟均值，峰值工作集按进程跨轮平均。

| 整图 CTC | 加快次数 | 基线 → 候选 ms | 峰值工作集 MiB |
|---|---:|---:|---:|
| 20 页回归集 | 31/40 | 1453.17 → 1430.47 | 398.30 → 399.23 |
| 24 张 SROIE 收据 | 32/48 | 3337.77 → 3336.63 | 499.69 → 500.78 |

8 线程回归集平均耗时下降 1.56%，两轮分别为 1444.11 → 1416.58、1462.24 → 1444.37 ms。收据两轮分别为 3587.04 → 3646.87、3088.51 → 3026.40 ms。尽管逐对速度比中位数为 1.016×，总耗时只减少 0.03%，无法确认密集页有稳定收益。没有排除慢样本。收据上未改动的 DET 平均耗时从 772.48 变为 790.41 ms。

两轮分别核对回归集 283 条与收据 1503 条预测，文本、置信度和坐标一致。收据原文 CER 均为 31.82%，整行准确率均为 59.16%，匹配框平均 IoU 均为 0.830222。这里只验证本地测试集。

另用单线程测单行 CTC，5 份输入各 2 轮，每轮取 3 次的中位数。10/10 对加快，平均 143.00 → 136.83 ms，减少 4.32%。商品页单线程整图 CTC 两轮一快一慢，均值 7451.84 → 7374.60 ms。8 线程整图 AR 同一页均值 1786.81 → 1775.18 ms。单页样本不足以推断总体趋势。

### 实现依据

- 用 `LWOCR_TRACE_FILE` 单独记录商品页和 006.ppm。后者有 95 行，基线的线程累计时间中，linear 占 line 的 57.6%，attention 占 21.7%。试验版本的 QK 从 1184 降至 983 ms，CTC 投影从 773 降至 700 ms。这些数值包含并行重叠，采集版有额外开销，不能相加作为墙钟收益。
- REC 宽投影按 6 行交错打包输入，使用原 K×8 权重，复用 16 个输出通道，最后加偏置。每个线程复用临时数组，宽度较大时缩小条带。CTC 的 19680 个完整列直接写入最终输出，剩下 5 列走带填充的尾块。
- QK 每次复用 6 个键计算 16 个查询，写入两组独立的 8 查询缓冲区，末尾仍按 8 查询处理。每个图像和每个头独立计算。Windows 静态 CRT 的 AVX2 最近舍入路径在同一次循环中完成平移、指数和 FP64 累加，保留逐项除法和原累加顺序。

### 复测命令

先保留基线 DLL，使用未创建过的输出目录。收据评分沿用上节环境。

```powershell
cmake --build build/cpu-1218 --config Release --parallel
ctest --test-dir build/cpu-1218 -C Release --output-on-failure
$opts='--base','build/cpu-1218/bf452c4.dll','--candidate','build/cpu-1218/Release/lw_openocr.dll','--mode','full','--threads','8','--warmup','0','--iterations','1','--rounds','2','--interleave'
$pages=(Get-ChildItem build/perf-input/page-*.ppm).FullName
$receipts=(Get-ChildItem build/sroie/*.ppm).FullName
python tools/perf/run_ab.py @opts --output build/cpu-1218/rec-full $pages
python tools/perf/run_ab.py @opts --output build/cpu-1218/rec-real $receipts
python tools/perf/check_rec_rounding.py build/cpu-1218/rec-real/0-base.json build/cpu-1218/rec-real/0-candidate.json --max-delta 0
python tools/perf/score_receipts.py build/cpu-1218/rec-real/0-base.json build/cpu-1218/rec-real/0-candidate.json build/sroie
$common='--base','build/cpu-1218/bf452c4.dll','--candidate','build/cpu-1218/Release/lw_openocr.dll','--warmup','0','--rounds','2','--interleave'
python tools/perf/run_ab.py @common --mode ctc --threads 1 --iterations 3 --output build/cpu-1218/rec-single build/line.ppm build/cpu-sparse/ratio3.ppm build/perf-input/grid-01-0.ppm build/perf-input/grid-02-0.ppm build/perf-input/grid-12-0.ppm
python tools/perf/run_ab.py @common --mode full --threads 1 --iterations 1 --output build/cpu-1218/rec-one build/page/page.ppm
python tools/perf/run_ab.py @common --mode full-ar --threads 8 --iterations 1 --output build/cpu-1218/rec-ar build/page/page.ppm
```

## 2026-12-19 | x64 CPU 整图裁剪与密集页调度

在同一台 Ryzen 7 7735H 上，用 Windows x64 Release、Strict FP32、AUTO 选择 AVX2。基线为 `bf452c4`（DLL `327c12172a1a`），候选 DLL `bab779531a37` 包含上节的 REC 实验。官方模型、分辨率、字符表和 C ABI 均保持原样。两个独立进程常驻模型，各自先执行一次冷调用，然后每页测一次，交替先后顺序。第二轮交换进程启动和执行顺序。下文耗时均为 C ABI 整图调用墙钟时间，不含冷调用、图片文件读取、模型加载及界面显示。峰值工作集包含输入和 Python 进程，按两轮取平均。

### 改动与分步验证

- 在 MSVC 汇编中确认原先 6×16 投影块的累加器初始化调用两次 `memset`。改用显式向量清零，投影条带统一为 96 行，扩大打包投影的适用范围。用 AVX2 对 Q 和 K 执行二维旋转位置编码，分图重置坐标，保留 V 原值。识别头分配大词表输出前释放编码器工作区。
- 对默认 32 行逻辑分组的多线程 CPU CTC，把可调度的裁图窗口扩大到 128 行。按尺寸分组、组内批量限制和原序回填不变。每条任务只执行一行，多个逻辑组可以共用一轮工作队列，长行先执行。单线程、AR、Vulkan、启用双行配对、显式设定小于 32 行的配置沿用原窗口。
- 在扩大窗口前后单独用 7 张收据（001、006、002、007、012、016、021）交替测两轮，比较 `ad11541dffaf` 与 `4d2f29aa7c8f`。这一组仅改调度，仍然串行裁剪。均值 2761.19 → 2619.38 ms，下降 5.14%，13/14 对更快，峰值工作集 389.91 → 388.93 MiB。这项收益已包含在最终版本对照中，不能与最终百分比相加。
- 最终版复用现有 CPU 线程池并行执行透视裁剪，在分配像素前按 32 MiB 预算划分窗口。每个任务写独立结果槽位，异常通过线程池传回。测试覆盖横竖框、空队列、32/128 行边界、预算恰好用尽、单行超预算、异常后复用线程池和不同图像的 RoPE 坐标隔离。

### 8 线程整图 CTC

| 测试集 | 基线均值 ms | 候选均值 ms | 平均耗时降幅 | 逐对速度比中位数 | 加快次数 | 进程峰值工作集 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 回归集 20 页 | 1423.81 | 1349.78 | 5.20% | 1.058× | 36/40 | 399.31 → 403.32 |
| SROIE 24 张收据 | 2900.06 | 2561.30 | 11.68% | 1.126× | 48/48 | 500.53 → 503.77 |

回归集两轮分别为 1429.42 → 1355.98、1418.20 → 1343.58 ms。收据为 2889.74 → 2548.81、2910.38 → 2573.79 ms。按各页的两轮平均值比较，44 张图均加快。回归集每页最多 32 行，不触发跨批调度。收据中 23 张超过 32 行，这 23 张平均 2946.67 → 2597.96 ms。最明显的是 74 行的 017.ppm，两轮平均 3776.12 → 3050.49 ms。

| 每页墙钟均值 ms | DET | 裁剪 | 其余流程（含 REC 和调度） |
|---|---:|---:|---:|
| 回归集 | 733.77 → 726.11 | 24.18 → 5.13 | 665.86 → 618.54 |
| 收据 | 696.33 → 689.90 | 46.27 → 8.49 | 2157.45 → 1862.90 |

候选在两组测试中峰值工作集分别增加 4.01、3.24 MiB。请求结束后进程私有提交量分别为 181.01 → 187.81、263.91 → 269.39 MiB。线程本地打包缓冲区会复用，释放编码器中间结果不保证进程立即归还内存。

两轮都检查了回归集 283 条和收据 1503 条预测。顺序、文本、坐标、检测分数与 REC 分数逐项一致。SROIE 的 1430 条标注中有 1316 条匹配，原文 CER 31.82%，整行准确率 59.16%，匹配框平均 IoU 0.830222，前后相同。该结果只说明本次数据上的输出一致性。

### 4 线程补测与跟踪

WinForms 默认在有足够逻辑处理器时使用 4 线程。用同一 C ABI 测商品页和 007、006、014 三张收据（16、29、95、128 行），两轮均值 3558.65 → 3324.41 ms，减少 6.58%，8/8 对更快。峰值工作集 361.08 → 363.03 MiB，268 条结果逐项一致。这里只测了四张图，没有计入 GUI 开销，不能与 8 线程全量数据直接计算线程加速比。

单独用 `LWOCR_TRACE` 版本跟踪 006.ppm，将上一轮留存的 `rec2.csv` 与本轮 `dense-trace.csv` 的最后一次请求对比。前者已包含 16 查询 QK。两次跟踪来自不同时间，主要用于解释调度，不参与上表计时。

| 95 行收据，8 线程 | 上轮跟踪 | 本次跟踪 |
|---|---:|---:|
| REC 工作队列轮数 | 3 | 1 |
| 各轮行任务占用率 | 95.81%、94.03%、90.12% | 98.12% |
| 各轮平均线程尾部等待之和 | 173.96 ms | 44.84 ms |
| RoPE 线程累计时间 | 211.76 ms | 68.48 ms |
| 本次请求累计分配量 | 1193.12 MiB | 1193.48 MiB |

每轮占用率为行任务耗时之和除以该轮 REC 墙钟时间和线程数。尾部等待为各线程完成最后一行到该轮 REC 结束的间隔，先按线程平均再跨轮求和。累计分配量包含已释放的内存，不能当作峰值工作集。候选的 linear 和 attention 分别占行任务累计时间的约 56% 和 22%，仍是后续重点。

### 复测

基线 DLL 为此前单独保留的 `bf452c4` Release 构建。基准脚本要求每次使用新目录，SROIE 的输入与评分依赖沿用前文的本地准备步骤。

```powershell
cmake --build build/cpu-1218 --config Release --parallel
ctest --test-dir build/cpu-1218 -C Release --output-on-failure
cmake --build build/pair --config Release --parallel --target pair_isolation rec_tests
ctest --test-dir build/pair -C Release -R "pair_isolation|rec_boundaries" --output-on-failure
$opts='--base','build/cpu-1218/bf452c4.dll','--candidate','build/cpu-1218/Release/lw_openocr.dll','--mode','full','--warmup','0','--iterations','1','--rounds','2','--interleave'
$pages=(Get-ChildItem build/perf-input/page-*.ppm).FullName
$receipts=(Get-ChildItem build/sroie/*.ppm).FullName
python tools/perf/run_ab.py @opts --threads 8 --output build/cpu-1218/dense-full $pages
python tools/perf/run_ab.py @opts --threads 8 --output build/cpu-1218/dense-real $receipts
python tools/perf/run_ab.py @opts --threads 4 --output build/cpu-1218/dense-four build/page/page.ppm build/sroie/007.ppm build/sroie/006.ppm build/sroie/014.ppm
foreach($kind in 'dense-full','dense-real','dense-four'){
    foreach($i in 0,1){
        python tools/perf/check_rec_rounding.py "build/cpu-1218/$kind/$i-base.json" "build/cpu-1218/$kind/$i-candidate.json" --max-delta 0
    }
}
$env:PYTHONPATH=(Resolve-Path build/perf-py).Path
python tools/perf/score_receipts.py build/cpu-1218/dense-real/0-base.json build/cpu-1218/dense-real/0-candidate.json build/sroie
```

跟踪版沿用已配置 `/DLWOCR_TRACE=1` 的 build/trace 目录。跟踪文件为追加写入，汇总工具读取最后一个请求。

```powershell
cmake --build build/trace --config Release --parallel --target lw_openocr
$env:LWOCR_TRACE_FILE='build/cpu-1218/dense-trace.csv'
python tools/perf/run_ab.py --base build/cpu-1218/bf452c4.dll --candidate build/trace/Release/lw_openocr.dll --threads 8 --warmup 0 --iterations 1 --mode full --output build/cpu-1218/dense-trace --child candidate build/page/page.ppm build/sroie/006.ppm > build/cpu-1218/dense-tracerun.json
python tools/perf/summarize_trace.py build/cpu-1218/dense-trace.csv --threads 8
```

## 2026-12-19 | REC 宽投影与分段 CTC

基线为上一节已完成跨批调度和并行裁剪的本地 DLL `bab779531a37`（`dense-prev.dll`），候选为 `ec418fb169ac`。两者均从 `bf452c4` 上的工作区构建，表中标识是 DLL SHA-256 前缀。这次只测增量，不能与上一节的降幅相加。平台为 Ryzen 7 7735H、Windows x64、MSVC Release、Strict FP32。官方模型、输入尺寸、词表和 C ABI 保持不变。

### 改动和边界

- AVX2 的门控和值投影共用一份打包输入。K ≥ 512 时每次处理 256 个通道，按原顺序继续累加 FP32 部分和，最后一段才加偏置。每个线程复用同一块打包缓冲区。
- 行级并行时，至少 48 个 token 的全局块复用已结束的 QKV 存储，依次执行输出投影、分块 SwiGLU 和降维。下采样也复用已结束的扩张缓冲区。各行独立计算 Attention。
- CPU AVX2 单行任务在没有空闲算子线程池时，按最多 48 个时间步投影完整的 19,685 类。最长 160 步时，单次需要的 logits 从 12.01 MiB 降到 3.60 MiB。这里统计有效数据大小，向量容量可能因之前的扩张层更大。工作区在同一轮队列的同一工作线程内跨行复用。
- 跨段保留前一个类别与双精度概率累加值，仅整行结束时清理文本。双行任务、可用算子线程池的单行任务和非 AVX2 CPU 保留整行投影。AR 和 Vulkan 不使用分段 CTC。新增测试逐元素对照投影与完整词表分数，覆盖非整块尾段、宽窄行切换、重复字符与空白分隔。

### 整图 C ABI 对照

每轮使用两个常驻子进程，按输入交替执行，两轮交换先后顺序。每图每轮各测一次，不额外预热。时间为全部页面和轮次的算术均值，峰值工作集为两轮各自进程峰值的均值。

| 线程与输入 | 基线 ms | 候选 ms | 耗时变化 | 配对加速比中位数 | 加快次数 | 峰值工作集 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 8 线程，回归集 20 页 | 1332.32 | 1333.20 | +0.07% | 1.003× | 21/40 | 403.15 → 400.44 |
| 8 线程，SROIE 24 张收据 | 2540.43 | 2508.40 | −1.26% | 1.013× | 36/48 | 493.35 → 482.24 |
| 4 线程，商品页及 007、006、014 | 3442.51 | 3349.99 | −2.69% | 1.018× | 8/8 | 363.00 → 361.56 |

- 回归集两轮分别为 1318.85 → 1323.87、1345.78 → 1342.54 ms，方向不一致，按持平处理。收据为 2543.83 → 2512.66、2537.03 → 2504.14 ms，按每张图两轮平均，21/24 张更快。4 线程为 3498.68 → 3360.23、3386.35 → 3339.75 ms，仅四张图，未计入界面开销。
- 收据中平均 DET 为 684.07 → 693.04 ms，裁剪 8.41 → 8.27 ms。整图减去两者后的剩余时间（含 REC 与调度）为 1847.95 → 1807.09 ms。进程结束时私有提交量均值为 279.63 → 266.45 MiB。4 线程组的私有提交量略增，154.11 → 154.94 MiB。
- 每轮 283、1503、268 个预测区域均通过零容差对照，包含文字、顺序、标记、坐标和分数。首轮收据评分中，两版均匹配 1316/1430 个标注，原文 CER 31.82%、整行准确率 59.16%、匹配框平均 IoU 0.830222。预测框之间的最小 IoU 为 1，未新增或删除预测。这些结果限于本次样本。

### 95 行收据的分配跟踪

对比 `dense-trace.csv` 与 `wide-finaltrace.csv` 中最后一张 `006.ppm`。以下为一次请求的累计分配量，含已释放空间。各作用域有嵌套，不能相加，跟踪版耗时不纳入上表。两份跟踪中商品页和收据共 111 个预测逐项一致。

| 统计范围 | 上轮 MiB | 本轮 MiB |
|---|---:|---:|
| 请求累计 | 1193.48 | 507.00 |
| 95 个行任务 | 950.90 | 264.42 |
| 编码器各阶段 | 580.30 | 163.87 |
| 下采样 | 90.82 | 60.76 |
| DET | 227.66 | 227.66 |

行任务的分配次数从 206,415 降至 196,915，主要减少了大块临时存储。分段路径的 `ctc` 作用域只到 256 通道特征，后续 `ctc.stream` 包含词表投影和解码，不能单独用前后两版的 `ctc` 时间计算提速。C ABI 计时仍把词表投影计入 REC head，解码单列。

本次 8 线程跟踪中，行任务累计 18,331.56 ms。线性层为 10,385.15 ms（56.7%），其中门控双投影和降维分别为 3,444.35、1,751.14 ms。门控前馈块含激活累计 5,678.65 ms（31.0%），Attention 为 4,060.39 ms（22.1%）。这些是跨线程累加值，不能直接当成整图时间。后续优先验证前馈层跨行权重复用，并保留逐图输出对照。

### 复测

沿用上一节的构建、输入与 Python 依赖。保留上一节候选为 `dense-prev.dll` 后重新编译。输出目录需为新目录。

```powershell
cmake --build build/cpu-1218 --config Release --parallel
ctest --test-dir build/cpu-1218 -C Release --output-on-failure
cmake --build build/pair --config Release --parallel --target pair_isolation rec_tests
ctest --test-dir build/pair -C Release -R "pair_isolation|rec_boundaries" --output-on-failure
$pages=(Get-ChildItem build/perf-input/page-*.ppm).FullName
$receipts=(Get-ChildItem build/sroie/*.ppm).FullName
python tools/perf/run_ab.py --base build/cpu-1218/dense-prev.dll --candidate build/cpu-1218/Release/lw_openocr.dll --threads 8 --warmup 0 --iterations 1 --mode full --interleave --rounds 2 --output build/cpu-1218/wide-full $pages
python tools/perf/run_ab.py --base build/cpu-1218/dense-prev.dll --candidate build/cpu-1218/Release/lw_openocr.dll --threads 8 --warmup 0 --iterations 1 --mode full --interleave --rounds 2 --output build/cpu-1218/wide-real $receipts
python tools/perf/run_ab.py --base build/cpu-1218/dense-prev.dll --candidate build/cpu-1218/Release/lw_openocr.dll --threads 4 --warmup 0 --iterations 1 --mode full --interleave --rounds 2 --output build/cpu-1218/wide-four build/page/page.ppm build/sroie/007.ppm build/sroie/006.ppm build/sroie/014.ppm
$env:PYTHONPATH=(Resolve-Path build/perf-py).Path
foreach($kind in 'wide-full','wide-real','wide-four'){
 foreach($i in 0,1){
   python tools/perf/check_rec_rounding.py "build/cpu-1218/$kind/$i-base.json" "build/cpu-1218/$kind/$i-candidate.json" --max-delta 0
   if($LASTEXITCODE){exit 1}
 }
}
python tools/perf/score_receipts.py build/cpu-1218/wide-real/0-base.json build/cpu-1218/wide-real/0-candidate.json build/sroie
```

单独构建跟踪版，使用已配置的 `build/trace`。汇总脚本只读取最后一个请求。

```powershell
cmake --build build/trace --config Release --parallel --target lw_openocr
$env:LWOCR_TRACE_FILE='build/cpu-1218/wide-finaltrace.csv'
python tools/perf/run_ab.py --base build/cpu-1218/dense-prev.dll --candidate build/trace/Release/lw_openocr.dll --threads 8 --warmup 0 --iterations 1 --mode full --output build/cpu-1218/wide-finaltrace --child candidate build/page/page.ppm build/sroie/006.ppm > build/cpu-1218/wide-finaltracerun.json
python tools/perf/summarize_trace.py build/cpu-1218/wide-finaltrace.csv --threads 8
```

## 2026-12-19 | 只加速 REC 的 AVX2 GELU 与 Attention Softmax（实验）

默认构建继续使用 Strict FP32。下文候选只开启 `LWOCR_FAST_GELU` 和 `LWOCR_FAST_SOFTMAX`，保持 `LWOCR_FAST_FP32=OFF`。两项开关独立，不需要启用 DET 的 FMA。使用 MSVC 14.40 x64 Release 构建，`dumpbin /DISASM` 检查候选的 avx_rows.obj，未见 FMA 指令。未改动官方权重、字符表、输入分辨率或解码规则。改动位于 REC 公共编码器，AR 也会使用开启的算子。

### 选择依据

上一节 95 行跟踪中，GELU 和 Attention Softmax 的线程累计时间为 1523.6 和 2104.8 ms，合计占行任务的 19.8%。跟踪有嵌套，百分比不代表整图可节省的时间。

在 001、006、page-00、002、007 五张图上，按上一节的方法用 8 线程做两轮试跑。各行是独立 A/B，均对照上一轮 DLL `ec418fb169ac`。不要跨行计算加速比。

| 试验 | SHA-256 前缀 | 基线 ms | 试验 ms | 耗时变化 | 更快次数 |
|---|---|---:|---:|---:|---:|
| 现有同尺寸双行调度 | 54352900108b | 2273.63 | 2354.03 | +3.54% | 3/10 |
| 单次调用处理整列 6×16 块 | 341fc2d29c6d | 2256.23 | 2295.72 | +1.75% | 4/10 |
| 仅 GELU | f66a53a28bb3 | 2230.34 | 2123.59 | −4.79% | 10/10 |
| GELU 与 Softmax | 4585d1ff2f2b | 2189.65 | 1984.13 | −9.39% | 10/10 |

双行开关保持关闭。双行还会改变队列窗口，这次对比不能单独衡量权重复用。移除了按整列调用的试验。GELU 和 Softmax 均保留为默认关闭的实验，未修改通用数学函数。

- GELU 在绝对值 [0,3) 和 [3,6) 两段分别对正态分布上尾概率做 12 次多项式插值。用 13 个第一类 Chebyshev 节点，分别在 1.5 和 4.5 附近展开，按奇偶幂并行求值。绝对值不小于 6 时上尾概率按零处理。每次处理 8 个通道，负输入直接用小尾概率。对 [-8,8) 中步长为 1/65536 的 1,048,576 个输入及分段边界附近的浮点数做了检查。与 double erfc 公式最大绝对差 3.84e-7，测试上限 6e-7。这是采样误差，未证明所有实数输入上的误差上界。
- Softmax 保留原有实验指数多项式、超范围回退与双精度分母。通过现有乘加函数选择分离乘加或显式 FMA，避免强制开启全局 FMA。
- 实验构建的 ABI 测试仅对 AVX2 与强制标量之间的识别分数采用已有 Fast 的 1e-5 绝对容差。文本、同 ISA 不同线程数仍须逐项一致。默认构建保留原来的零容差。整图验证额外检查分数是否跨过 0.5、0.7、0.8、0.9、0.95 五个示例阈值（大于等于即接受）。

### 整图对照

沿用上轮机器和输入。两轮交替执行，每图每轮各测一次，无额外预热。均值和峰值工作集按上节口径计算。各轮机器负载有波动，尤其是回归集基线已高于上轮，以下只比较同轮、同图的两个进程。

| 线程与输入 | 基线 ms | 实验 ms | 耗时变化 | 配对加速比中位数 | 加快次数 | 峰值工作集 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 8 线程，回归集 20 页 | 1837.09 | 1716.77 | −6.55% | 1.068× | 38/40 | 401.55 → 401.39 |
| 8 线程，SROIE 24 张收据 | 3787.38 | 3400.92 | −10.20% | 1.116× | 46/48 | 481.36 → 481.18 |
| 4 线程，商品页及 007、006、014 | 5810.35 | 5203.93 | −10.44% | 1.121× | 8/8 | 361.85 → 361.58 |

4 线程只测四张图，两轮为 5824.30 → 5229.95、5796.40 → 5177.92 ms。每轮 268 个预测区域最大 REC 分差为 3.34e-6，文字、检测结果与阈值决策均未变化。这组图片与 8 线程测试集不同，未纳入 WinForms 界面开销。

回归集两轮均值分别为 1834.74 → 1678.45 和 1839.45 → 1755.09 ms。收据分别为 4362.38 → 3909.83 和 3212.38 → 2892.02 ms。两轮收据绝对耗时相差较大，同轮降幅分别为 10.37% 和 9.97%。按每张图两轮均值比较，回归集 18/20、收据 23/24 更快。

扣除 DET 和裁剪后，回归集每页剩余时间从 865.51 降至 755.31 ms，收据从 2815.73 降至 2440.50 ms。这部分包含 REC 和调度。收据进程结束时的私有提交量从 264.80 增至 265.96 MiB，峰值工作集变化很小。

回归集每轮 283 个区域最大 REC 分差 9.18e-6，收据每轮 1503 个区域最大分差 7.33e-6。文字、顺序、标记、检测框和检测分数逐项相同，示例阈值没有跨越。首轮 SROIE 评分均匹配 1316/1430 个标注，原文 CER 31.82%、整行准确率 59.16%、匹配框平均 IoU 0.830222。两版预测框之间最小 IoU 为 1。回归集含样例变形和重复文本，不能视作 20 张独立标注图。仍需更多中文长行、业务阈值和其他处理器验证，暂不更改默认选项。

### 验证范围

- 组合实验 `build/gelu` 的 Release CTest 13/13 通过，含 CTC、AR、参考对照和 ABI。Python 舍入检查脚本单测 3/3 通过。
- 默认 `build/cpu-1218` 重建后 rec_boundaries、abi_rec、abi_layout_errors 通过 3/3。对照 `ec418fb169ac`，商品页、page-11 和 006 的 127 个预测区域通过零容差检查。该测试只验证输出。
- 另建 `build/gelu-fma`，同时开启 `LWOCR_FAST_FP32`、`LWOCR_FAST_GELU`、`LWOCR_FAST_SOFTMAX` 和 `LWOCR_STREAM_FFN`，rec_boundaries 与 abi_rec 通过 2/2。没有用此配置报告速度。

### 复测命令

使用上一节保留的候选 DLL 作为基线。下列目录须为新目录。输入、Python 评分依赖与上文相同。`--diagnose-rounding` 负责保存存在浮点差异的两份报告，独立脚本再对每轮的全部结果执行验收。

```powershell
cmake -S . -B build/gelu -G "Visual Studio 17 2022" -A x64 -DLWOCR_FAST_GELU=ON -DLWOCR_FAST_SOFTMAX=ON -DLWOCR_FAST_FP32=OFF
cmake --build build/gelu --config Release --parallel
ctest --test-dir build/gelu -C Release --output-on-failure
python tools/perf/test_rec_rounding.py -v
$pages=(Get-ChildItem build/perf-input/page-*.ppm).FullName
$receipts=(Get-ChildItem build/sroie/*.ppm).FullName
python tools/perf/run_ab.py --base build/cpu-1218/wide-prev.dll --candidate build/gelu/Release/lw_openocr.dll --threads 8 --warmup 0 --iterations 1 --mode full --diagnose-rounding --interleave --rounds 2 --output build/cpu-1218/combo-full $pages
if($LASTEXITCODE){exit 1}
python tools/perf/run_ab.py --base build/cpu-1218/wide-prev.dll --candidate build/gelu/Release/lw_openocr.dll --threads 8 --warmup 0 --iterations 1 --mode full --diagnose-rounding --interleave --rounds 2 --output build/cpu-1218/combo-real $receipts
if($LASTEXITCODE){exit 1}
python tools/perf/run_ab.py --base build/cpu-1218/wide-prev.dll --candidate build/gelu/Release/lw_openocr.dll --threads 4 --warmup 0 --iterations 1 --mode full --diagnose-rounding --interleave --rounds 2 --output build/cpu-1218/combo-four build/page/page.ppm build/sroie/007.ppm build/sroie/006.ppm build/sroie/014.ppm
if($LASTEXITCODE){exit 1}
$env:PYTHONPATH=(Resolve-Path build/perf-py).Path
foreach($kind in 'combo-full','combo-real','combo-four'){
 foreach($i in 0,1){
   python tools/perf/check_rec_rounding.py "build/cpu-1218/$kind/$i-base.json" "build/cpu-1218/$kind/$i-candidate.json" --max-delta 1e-5 --threshold 0.5 --threshold 0.7 --threshold 0.8 --threshold 0.9 --threshold 0.95
   if($LASTEXITCODE){exit 1}
 }
}
python tools/perf/score_receipts.py build/cpu-1218/combo-real/0-base.json build/cpu-1218/combo-real/0-candidate.json build/sroie
```

## 2026-12-19 | DET 连续相同区域复用实验

基线为 697cd56 的 Strict FP32 DLL（4fe064ea5388）。先试了稀疏掩码预判和归一化融合，五图 DET 均值从 680.13 增至 685.55 ms，已撤回。第二个候选（73121bc2778a）仅在线程负责的空间区间内复用相同投影，输入及先前通道部分和必须逐字节相同。首编遇到 avx_project_slice 声明顺序问题，调整定义位置后通过。实验最终放在 LWOCR_DET_FLAT_RUNS 下，默认 OFF。

| 8 线程，两轮交替 | 基线 ms | 实验 ms | 更快次数 | 峰值工作集 MiB |
|---|---:|---:|---:|---:|
| 五图仅 DET | 680.06 | 660.54 | 8/10 | 273.71 → 273.59 |
| 混合八图整图 | 2049.30 | 2054.62 | 7/16 | 375.88 → 375.84 |
| 长票据六图整图 | 3686.45 | 3722.58 | 0/12 | 392.39 → 392.46 |

混合组和长票据组 DET 阶段均值分别从 726.10 降至 710.78、758.30 降至 730.81 ms。整图分别慢 0.26% 和 0.98%，不启用。两轮各 302、481 个区域通过 check_rec_rounding.py --max-delta 0。两组有重叠。下一步优先复测 REC 激活加速在更多真实中文页上的表现。

构建与验证使用 cmake --build build/cpu-1218 --config Release --parallel 和 ctest --test-dir build/cpu-1218 -C Release --output-on-failure。实验候选通过 13/13。加开关后 ON、OFF 分别重建 lw_openocr 和 rec_tests，rec_boundaries 与 abi_rec 均通过 2/2，最后恢复 OFF。未跑远端 CI。

复测使用上节同机脚本，先保留基线 strict697.dll，再配置 -DLWOCR_DET_FLAT_RUNS=ON 并重建。以下输出目录需为空且未创建。

```powershell
python tools/perf/run_ab.py --base build/cpu-1218/strict697.dll --candidate build/cpu-1218/Release/lw_openocr.dll --threads 8 --warmup 0 --iterations 2 --mode det --interleave --rounds 2 --output build/cpu-1218/det-flat build/sroie/001.ppm build/sroie/006.ppm build/perf-input/page-00.ppm build/sroie/002.ppm build/sroie/007.ppm
python tools/perf/run_ab.py --base build/cpu-1218/strict697.dll --candidate build/cpu-1218/Release/lw_openocr.dll --threads 8 --warmup 0 --iterations 1 --mode full --interleave --rounds 2 --output build/cpu-1218/det-final build/sroie/001.ppm build/sroie/006.ppm build/perf-input/page-00.ppm build/sroie/002.ppm build/sroie/007.ppm build/perf-input/page-01.ppm build/perf-input/page-11.ppm build/perf-input/page-19.ppm
python tools/perf/run_ab.py --base build/cpu-1218/strict697.dll --candidate build/cpu-1218/Release/lw_openocr.dll --threads 8 --warmup 0 --iterations 1 --mode full --interleave --rounds 2 --output build/cpu-1218/det-long build/sroie/011.ppm build/sroie/009.ppm build/sroie/017.ppm build/sroie/014.ppm build/sroie/006.ppm build/sroie/021.ppm
```

## 2026-12-19 | 中英混排 REC 实验复测

- 在 697cd56 上以 DET_FLAT_RUNS 关闭的 Strict DLL（6f4f33f95031）为基线。AVX2 查询 8×8 转置在五图两轮中从 2259.40 变为 2316.48 ms，仅 3/10 更快，已撤回。恢复后重新编译 build/cpu-1218 的 Release lw_openocr 和 rec_tests，ctest -R "rec_boundaries|abi_rec" 通过 2/2。
- 使用既有实验 DLL 4585d1ff2f2b（仅 FAST_GELU 和 FAST_SOFTMAX），8 线程整图交替两轮。按标注行数排序，从 lw-generated-ocr 的 100 张中等距抽 12 张合成图。24/24 对更快，均值 1333.00 → 1202.91 ms，耗时下降 9.76%。峰值工作集 400.77 → 400.25 MiB，结束时私有提交量 183.99 → 185.61 MiB。
- 两轮各 116 个预测框的文字、检测、顺序一致，最大 REC 分差 9.36e-6，通过 1e-5 和五档阈值检查。按页逐字匹配并保留重复次数，均命中 54/74 标注行，不验证顺序与坐标。原始标注为旋转后画布的轴对齐外接框，score_receipts.py 在 IoU ≥ 0.5 下仅匹配 14/74，原文 CER 187.51% 包含大量未匹配框的插入与删除，不能据此推断单行识别准确率。
- 尚未验证独立人工标注中文票据或远端 CI。下一步重点检查分行与旋转标注匹配，默认保持严格模式。

```powershell
python tools/perf/prepare_mixed.py E:/My-Code/PPOCR/lw.PPOCR.C/build-local-data/lw-generated-ocr build/mixed12
if($LASTEXITCODE){exit 1}
$pages=(Get-ChildItem build/mixed12/*.ppm).FullName
python tools/perf/run_ab.py --base build/cpu-1218/qbase.dll --candidate build/gelu/Release/lw_openocr.dll --threads 8 --warmup 0 --iterations 1 --mode full --diagnose-rounding --interleave --rounds 2 --output build/cpu-1218/mixed-ab $pages > build/cpu-1218/mixed-ab.log
if($LASTEXITCODE){exit 1}
$env:PYTHONPATH=(Resolve-Path build/perf-py).Path
python tools/perf/score_receipts.py build/cpu-1218/mixed-ab/0-base.json build/cpu-1218/mixed-ab/0-candidate.json build/mixed12 > build/cpu-1218/mixed-score.json
if($LASTEXITCODE){exit 1}
Get-Content build/cpu-1218/mixed-score.json -Tail 46
foreach($i in 0,1){
python tools/perf/check_rec_rounding.py "build/cpu-1218/mixed-ab/$i-base.json" "build/cpu-1218/mixed-ab/$i-candidate.json" --max-delta 1e-5 --threshold 0.5 --threshold 0.7 --threshold 0.8 --threshold 0.9 --threshold 0.95
}
python tools/perf/prepare_mixed.py build/mixed12 --report build/cpu-1218/mixed-ab/0-candidate.json
```

## 2026-12-25 | Vulkan FP32 整图投影与特征拼接

本地 Windows x64，基线 `3f74675`。500×500 样例 16 行，整图 CTC 耗时在 RTX 4060 Laptop 上下降 18.31%，在 Radeon(TM) Graphics 上下降 5.25%。整图 AR 分别下降 10.30% 和 3.69%。官方权重、输入尺寸、字符表、CPU 路径及 ABI 不变。

| GPU | 模式 | DET 基线 → 候选 ms | REC 基线 → 候选 ms | 整图基线 → 候选 ms | 耗时下降 |
|---|---|---:|---:|---:|---:|
| RTX 4060 Laptop | CTC | 136.63 → 108.16 | 113.59 → 93.02 | 275.10 → 224.74 | 18.31% |
| RTX 4060 Laptop | AR | 136.91 → 107.93 | 227.14 → 214.16 | 386.10 → 346.31 | 10.30% |
| AMD Radeon(TM) Graphics | CTC | 534.85 → 500.44 | 416.02 → 396.47 | 974.05 → 922.90 | 5.25% |
| AMD Radeon(TM) Graphics | AR | 537.85 → 499.59 | 698.19 → 689.05 | 1258.87 → 1212.46 | 3.69% |

- 同机同卡交替运行基线、候选、候选、基线。每次独立启动，`--modes 35 --repeat 5`，各模式去掉第一次，分别取后四次中位数，再平均两轮。使用 C ABI 计时，不含创建实例与加载模型。整图含预处理、裁剪和结果组装，各列独立统计。日志为本地 `build/vkbench/vec-{0,1}-{0..3}.log`。基线与候选 DLL 的 SHA-256 前缀分别为 `2b2acefb38e7`、`8da4f159d987`。
- Wide/Narrow 在共享内存中保留连续四通道，按原顺序执行四次乘加。DCN 偏移与 CTC 末层物理行宽补齐至 56 和 19688，采样与 Top 仍只消费原始 54 个参数及 19685 个类别。QK 调整共享内存布局，Softmax 保留每线程最多十个值，沿用原归约树。
- DET 直接写入聚合张量的独立通道区间，深度卷积经 BN 写入，减少 30 次复制调度。整图 CTC 调度 2866 → 2836，AR 9954 → 9924。5×5 步长 1 卷积固定索引，保留标量归约。舍弃拖慢 REC 的 8×8 寄存器分块，以及导致 Radeon 混排图 REC 分差达到 0.01343 的向量化深度卷积。
- 单独诊断可在创建实例前设 `LWOCR_VULKAN_PROFILE=1`。支持时间戳的队列在 stderr 输出 `LWOCR_VK kernel p3 p4 p5 p6 ms`，中间四项为各着色器的推送常量索引 3–6，每次提交最多记录前 1024 个调度，包含调度间屏障。RTX CTC 两次均值中 Wide 122.42 → 97.76 ms，Gemm 11.58 → 0.93 ms，部分工作迁入 Wide。计时表关闭此诊断。

Release 构建成功，CTest 13/13。两块 GPU 的五种模式各运行两次通过，增加了同页 RGB 与带行填充 BGR 的逐项一致性检查。另用本地 build/mixed12 的 12 张中英混排合成图逐卡对比 CTC，每卡 116 行，文字、顺序、检测分、识别分、polygon 和 quad 与同卡基线完全一致。此项验证回归，不代表独立真实样本的准确率。未测峰值显存、其他驱动及远端 CI。

本地复测使用已生成的 line、page 与 ar 参考文件。在 PowerShell 中执行

```powershell
cmake --build build/vkbench --config Release --parallel
ctest --test-dir build/vkbench -C Release --output-on-failure
foreach ($i in 0,1) {
    python tests/parity/vulkan.py --dll build/vkbench/Release/lw_openocr.dll --index $i --repeat 2
    foreach ($dll in 'base3f.dll','Release/lw_openocr.dll','Release/lw_openocr.dll','base3f.dll') {
        python tests/parity/vulkan.py --dll "build/vkbench/$dll" --index $i --modes 35 --repeat 5
    }
}
```

`base3f.dll` 为改动前保存的 Release DLL。显卡索引按本机枚举结果选择。

## 2026-12-25 | Vulkan 原图上传与 AR 分段回读

同机复测上一轮候选 DLL `8da4f159d987` 与本轮 `1027729a57c5`。500×500 样例 16 行，RTX 4060 Laptop 整图 CTC / AR 耗时分别下降 14.29% / 11.45%，Radeon(TM) Graphics 下降 16.15% / 12.77%。主要收益来自 DET 输入处理。

| GPU | 模式 | DET 前 → 后 ms | REC 前 → 后 ms | 整图前 → 后 ms | 耗时下降 |
|---|---|---:|---:|---:|---:|
| RTX 4060 Laptop | CTC | 106.433 → 75.363 | 89.983 → 89.030 | 221.900 → 190.192 | 14.29% |
| RTX 4060 Laptop | AR | 106.350 → 75.358 | 207.630 → 198.835 | 338.285 → 299.538 | 11.45% |
| AMD Radeon(TM) Graphics | CTC | 495.855 → 347.592 | 380.952 → 383.960 | 903.005 → 757.175 | 16.15% |
| AMD Radeon(TM) Graphics | AR | 498.360 → 350.277 | 665.983 → 663.030 | 1192.100 → 1039.855 | 12.77% |

以本机 GPU 0、1 分别执行上一节的配对命令，将基线 DLL 改为 `vec-prev.dll`。按旧、新、新、旧启动独立进程，每模式 5 次，去掉首次后取中位数再平均两轮。C ABI 整图时间不含模型加载，关闭 Vulkan 时间戳。原始日志位于本地 `build/vkbench/round2-{0,1}-{0..3}.log`。

- 新增 Resize 着色器。沿用 CPU 生成的 Q22 滤波系数，两次独立取整，通过查表复现 FP32 归一化，保持 1600×1600 检测输入与补零规则。原始像素直接写到已有暂存区，移除主机中间大张量。按数据布局计算，样例每次 DET 上传从 30,720,000 降到 817,040 字节（含系数与查表数据）。单边超过 8192、单轴滤波超过 16 项或含表数据超过 32 MiB 时保留 CPU 缩放及 GPU 推理。
- AR 在 GPU 上直接使用上一步预测索引，每 4 步回读一次。保留 200 步上限，遇首个结束符停止接收，最多额外计算 3 步。样例从 207 次回读降到 56 次，整图调度数从 9924 增至 10469。Radeon 的 AR 识别阶段收益较小，CTC 识别阶段略慢。
- 128 列投影与共享内存双缓冲均未取得稳定收益，已撤回。移除试验模块后曾出现 CMake 旧依赖和一次增量构建访问异常，重新配置并干净重建后未复现。

干净重建 Release 后 CTest 13/13。两块 GPU 均通过五模式测试。新增同图 3501×3201 带行填充灰度输入与超出上传容量的 RGB 输入对照，GPU 与 CPU 缩放路径的检测结果完全一致。另用本地 12 张中英混排合成图逐卡对比两版 CTC、AR，每卡每模式 116 行，文字、顺序、两项分数及 polygon、quad 完全一致。未测真实文档准确率、显存峰值及远端 CI。

## 2026-12-26 | Vulkan 编码器 QKV 融合与裁剪、缩放

Windows x64 Release，同一台机器对比上一轮本地 DLL `1027729a57c5` 和本轮 `eb9a5ef02f6b`。500×500 商品图，16 行。RTX 4060 Laptop 的整图 CTC / AR 耗时下降 7.18% / 4.30%，Radeon(TM) Graphics 下降 6.44% / 4.39%。

| GPU | 模式 | DET 前 → 后 ms | REC 前 → 后 ms | 整图前 → 后 ms | 耗时下降 |
|---|---|---:|---:|---:|---:|
| RTX 4060 Laptop | CTC | 75.860 → 75.698 | 89.910 → 85.593 | 189.317 → 175.730 | 7.18% |
| RTX 4060 Laptop | AR | 73.810 → 74.157 | 197.200 → 194.603 | 295.567 → 282.862 | 4.30% |
| AMD Radeon(TM) Graphics | CTC | 332.945 → 332.145 | 381.428 → 343.980 | 739.433 → 691.780 | 6.44% |
| AMD Radeon(TM) Graphics | AR | 342.058 → 342.783 | 651.000 → 614.735 | 1019.307 → 974.510 | 4.39% |

按旧、新、新、旧启动独立进程。每版每设备均执行 `python tests/parity/vulkan.py --dll <DLL> --index <0或1> --modes 35 --repeat 5`，每模式丢弃首次，分别取后四次中位数，再平均同版两轮。使用 C ABI 计时，排除模型加载，关闭时间戳。各列独立统计，REC 为 Vulkan 识别调用。原始日志在本地 `build/vkbench/round3-{0,1}-{0..3}.log`。

- 编码器投影写出时完成 RoPE，按行、Q/K/V、注意力头、token、通道排列。每行独立计算位置。解码器继续使用原缓存布局。样例单页调度数 CTC 从 2837 减至 2677，AR 从 10469 减至 10309。
- Softmax 由 32 个线程各处理四个相邻元素，保留原有 128 路求和顺序。独立时间戳分析中 RTX 的该项耗时从约 8.6 ms 降到 5.1 ms，Radeon 约 56 ms，变化很小。投影预取与子组交换试验未获得稳定的跨卡收益，已撤回。
- 共享的主机裁剪使用 32 档三次插值系数表，三通道共用坐标。常规 RGB/BGR 缩放合并三通道读入，垂直滤波连续遍历整行，保留两次 Q22 取整。新路径中间图最多 3 MiB，灰度和超出阈值的输入保留原分平面路径。RTX 的 CTC 裁剪从 13.73 降到 8.98 ms，预处理从 10.88 降到 5.57 ms。DET 基本持平。

CTest 13/13，两块 GPU 都通过五模式回归。新增 40×112 和 32×640 两种网络输入的不同内容正反配对、奇数尾行和带填充 BGR 检查。12 张中英混排合成图，每卡每模式 116 行，新旧两版的文本、顺序、检测与识别分数、polygon 和 quad 完全一致。本地随机对照中 624 个裁剪块（9,369,929 像素）逐字节相同，1,269 次预处理（20,873,088 个 FP32 值）逐位相同。未测真实文档准确率、显存峰值及远端 CI。

## 2026-12-26 | Vulkan AR 双行解码与投影权重复用

Windows x64 Release，上一轮本地 DLL `eb9a5ef02f6b` 对比 `8ac4c209ec11`。500×500 商品图 16 行，整页 AR 在 RTX 4060 Laptop 上耗时下降 13.70%，在 Radeon(TM) Graphics 上下降 9.79%。另用 12 张中英混排合成图复测，平均每页分别下降 13.26% 和 10.03%。CTC 未见稳定收益。

| GPU | 工作负载 | 上轮 ms | 本轮 ms | 耗时变化 |
|---|---|---:|---:|---:|
| RTX 4060 Laptop | 商品图 AR 整页 | 283.683 | 244.827 | −13.70% |
| AMD Radeon(TM) Graphics | 商品图 AR 整页 | 997.037 | 899.453 | −9.79% |
| RTX 4060 Laptop | 12 页 AR 平均 | 267.607 | 232.129 | −13.26% |
| AMD Radeon(TM) Graphics | 12 页 AR 平均 | 887.247 | 798.271 | −10.03% |
| RTX 4060 Laptop | 商品图 CTC 整页 | 176.205 | 178.685 | +1.41% |
| AMD Radeon(TM) Graphics | 商品图 CTC 整页 | 711.118 | 703.885 | −1.02% |

商品图按旧、新、新、旧在同一设备上分别启动独立进程，运行 `python tests/parity/vulkan.py --dll <DLL> --index <0或1> --modes 35 --repeat 5`。按模式丢弃首次，取余下四次 C ABI 耗时中位数，再平均同版两轮。关闭时间戳，排除模型加载。AR 识别阶段在 RTX 上从 195.343 降到 153.843 ms，在 Radeon 上从 633.110 降到 533.400 ms。每页调度从 10,309 次降至 7,437 次。另按新、旧、旧、新单测 CTC，RTX 为 180.275 → 181.243 ms（+0.54%），Radeon 为 701.757 → 707.835 ms（+0.87%）。RTX 两轮均小幅变慢，Radeon 方向相反。

混排测试按新、旧、旧、新启动进程，预热第一张，然后按文件名顺序运行 12 张图，计量每次 `lwocr_run` 的主机墙钟时间，平均两轮共 24 次。两组时间使用各自一致的计时方式。原始日志与结果保存在本地 `build/vkbench/round4-*`、`reverse4-*`、`mixrev4-*`。

- 先用 Vulkan 时间戳定位热点。旧版单步投影在商品图上累计约 56 / 177 ms（RTX / Radeon），其中 19,685 类输出投影约 29 / 104 ms。时间戳仅用于诊断。
- 同一逻辑批内尺寸相同、工作区充足且 `micro_batch >= 2` 时，AR 编码和解码可两行并行。每行有自己的视觉特征、历史 KV、预测、置信度和结束符。每四步回读一次，各行仅接收首个结束符之前的文字。只剩一行时，保留其原缓存索引切换单行投影。奇数尾行、工作区不足和 `micro_batch=1` 走单行。两步回读的试验未带来稳定收益。
- 加载时按 16 列打包 AR 单步投影权重，最后一块补齐但不改变逻辑类别数。单、双行使用同一着色器的两个特化管线，保持八路累加顺序。自注意力旋转和 KV 写入合并，跨注意力投影按头存储，K 连续读 token，V 连续读通道。未改模型文件、字符表、分辨率、解码上限或 C ABI。

Vulkan Release CTest 13/13、两卡五模式通过。批量回归覆盖 CTC 和 AR 的正反顺序、空白行、奇数尾行、极宽行和带填充 BGR，检查可合批时调度数确实减少。两卡强制单行 AR 另测通过。混排 12 页共 116 行，两卡逐模式对照新旧 CTC、AR 的文字、顺序、两项分数和 polygon、quad 完全一致。关闭 Vulkan 另建 CPU Release，abi_rec、ar_tokens_and_batch、ar_full_page 通过 3/3。未验证真实标注文档准确率、峰值显存和远端 CI。

## 2026-12-26 | Vulkan 检测窗口复用与整图 Attention 分块

Windows x64 Release。以已推送的 `93adec6`（DLL SHA-256 前缀 `8ac4c209ec11`）对比本地候选 `58d426ce7e0d`。500×500 商品图 16 行，RTX 4060 Laptop 的整图 CTC / AR 耗时下降 9.92% / 7.43%，AMD Radeon(TM) Graphics 下降 7.08% / 6.34%。

| GPU | 模式 | DET 前 → 后 ms | REC 前 → 后 ms | 整图前 → 后 ms | 整图耗时下降 |
|---|---|---:|---:|---:|---:|
| RTX 4060 Laptop | CTC | 75.905 → 66.810 | 86.760 → 79.000 | 177.125 → 159.558 | 9.92% |
| RTX 4060 Laptop | AR | 74.605 → 64.977 | 149.893 → 143.480 | 238.902 → 221.163 | 7.43% |
| AMD Radeon(TM) Graphics | CTC | 334.805 → 301.660 | 348.410 → 330.455 | 696.612 → 647.325 | 7.08% |
| AMD Radeon(TM) Graphics | AR | 347.715 → 322.265 | 518.960 → 489.205 | 881.517 → 825.625 | 6.34% |

按旧、新、新、旧启动独立进程，每卡执行 `python tests/parity/vulkan.py --dll <DLL> --index <0或1> --modes 35 --repeat 5`。按模式去掉首次，分别取后四次 C ABI 耗时中位数，再平均同版两轮。关闭 Vulkan 时间戳，排除模型加载。各阶段独立统计，整图还包括裁剪、预处理和结果组装。原始计时在本地 `build/vkbench/round5-{0,1}-{0..3}.log`。

- 检测输入的池化与卷积分支分别写入拼接张量的两个通道区间。后续聚合块在激活后直接加上残差，省去两次拼接复制和两次独立加法。
- 步长 1、宽度为 4 的倍数的 5×5 深度卷积，每个线程计算同一通道的四个相邻输出。每行窗口用 8 个输入替代重复读取的 20 个，保持各输出原本的累加顺序，BN 单独执行。其他形状沿用逐点计算。
- 整图引擎在检测完成后复用现有工作区。可用工作区达到 128 MiB 时，按每行的头数、序列长度和批大小，在 16 MiB 分数矩阵预算内增大查询块。较小工作区保留原策略。没有增大设备缓冲区申请值。商品图调度数 CTC 从 2,677 降至 2,127，AR 从 7,437 降至 6,887。
- 撤回了改变检测分数的深度卷积与 BN 融合。四行 Softmax、8×8 寄存器块、投影权重重新排列、缩小查询块和放大插值分块未表现出足够的整体收益，也已撤回。

Release 构建成功，CTest 13/13。两卡分别通过五模式回归。另用 12 张中英混排合成图，每卡每模式 116 行，对比两版 CTC 和 AR 的文字、顺序、检测分数、识别分数、polygon 及 quad，全部相同。混排图仅用于输出回归。未测真实标注文档准确率和显存峰值。

<a id="v120"></a>

## v1.2.0 对比 v1.1.0 · Windows x64 整图识别

同一台 Ryzen 7 7735H 笔记本，Windows x64、MSVC 19.40.33813、Release、默认 FP32。旧版从正式标签 `v1.1.0`（`337f84f`）重新编译，未使用 GitHub 发布包内的二进制。v1.2.0 性能测试构建为 `93adec6` 加本节之前的检测窗口复用与 Attention 分块改动。两版使用相同的官方模型、字符表和图片。DLL 的 SHA-256 前缀分别为 CPU `10861ad0469a → 49f4522906dd`，Vulkan `8e6e1fa285cc → 58d426ce7e0d`。

### 500×500 商品图，16 行

| 测试 | v1.1.0 ms | v1.2.0 ms | 加速比 | 耗时下降 | 进程峰值工作集 MiB |
|---|---:|---:|---:|---:|---:|
| RTX 4060 Laptop · CTC | 273.91 | 164.38 | 1.67× | 39.99% | 360.2 → 360.6 |
| RTX 4060 Laptop · AR | 384.90 | 229.18 | 1.68× | 40.46% | 495.7 → 500.6 |
| AMD Radeon Graphics · CTC | 953.73 | 678.12 | 1.41× | 28.90% | 844.3 → 844.7 |
| AMD Radeon Graphics · AR | 1,229.78 | 867.89 | 1.42× | 29.43% | 964.8 → 964.8 |
| CPU 8 线程 · CTC | 1,851.57 | 1,639.05 | 1.13× | 11.48% | 358.5 → 359.9 |
| CPU 8 线程 · AR | 1,968.89 | 1,741.37 | 1.13× | 11.56% | 414.5 → 417.0 |
| CPU 4 线程 · CTC | 2,616.16 | 2,364.54 | 1.11× | 9.62% | 349.2 → 350.3 |
| CPU 4 线程 · AR | 2,665.55 | 2,441.79 | 1.09× | 8.39% | 405.3 → 406.3 |

### 12 页中英混排合成图，116 条输出，按页平均

| 测试 | v1.1.0 ms | v1.2.0 ms | 加速比 | 耗时下降 | 进程峰值工作集 MiB |
|---|---:|---:|---:|---:|---:|
| RTX 4060 Laptop · CTC | 221.33 | 132.51 | 1.67× | 40.13% | 360.5 → 360.9 |
| RTX 4060 Laptop · AR | 355.21 | 222.16 | 1.60× | 37.46% | 494.9 → 500.9 |
| AMD Radeon Graphics · CTC | 793.38 | 549.12 | 1.44× | 30.79% | 844.1 → 844.8 |
| AMD Radeon Graphics · AR | 1,109.60 | 771.05 | 1.44× | 30.51% | 964.9 → 964.6 |
| CPU 8 线程 · CTC | 1,608.42 | 1,407.64 | 1.14× | 12.48% | 362.8 → 365.8 |
| CPU 8 线程 · AR | 1,760.28 | 1,553.92 | 1.13× | 11.72% | 420.7 → 421.5 |

### 收据、历史回归集和单行

| 测试 | v1.1.0 ms | v1.2.0 ms | 加速比 | 耗时下降 | 进程峰值工作集 MiB |
|---|---:|---:|---:|---:|---:|
| RTX CTC · 24 张 SROIE 收据 | 495.86 | 328.17 | 1.51× | 33.82% | 360.5 → 360.8 |
| CPU 8 线程 CTC · 20 页回归集 | 1,596.79 | 1,392.56 | 1.15× | 12.79% | 366.0 → 367.7 |
| CPU 1 线程 CTC · 单行样例 | 141.43 | 130.85 | 1.08× | 7.49% | 194.4 → 194.2 |

每个配置按旧、新、新、旧各启动独立进程，复用模型，先预热一次。主机墙钟只包围 `lwocr_run`，包括检测、裁剪、识别和 GPU 回读，不含加载模型、读图、图像解码和界面绘制。多页测试在每个进程内按文件名顺序逐页运行一遍，取每页算术平均。商品图每进程正式测 5 次（CPU 4 线程测 3 次），单行 6 次，取中位数。最后平均同版两个进程的结果。加速比等于旧版耗时除以新版耗时。工作集为两轮 Python 驱动进程峰值的均值，含模型初始化和驱动开销，未测 GPU 峰值显存。

在同一设备、同一模式内比较，以上各组的新旧输出条数、顺序、文本、置信度、polygon 和 quad 全部一致。20 页回归集共 283 条输出，新版在 40/40 次配对中耗时更短。混排合成图只用于性能和版本一致性比较，标注切行与检测框不完全对应。

RTX CTC 在 24 张 SROIE 收据上有 48/48 次配对更快。两版均输出 1,503 条结果，按 `tools/perf/score_receipts.py` 以 IoU ≥ 0.5 做一对一匹配，1,430 条标注中匹配 1,316 条。原始 CER 为 31.81%，整行准确率 59.16%，忽略大小写后分别为 15.74% 和 76.01%。两版指标相同，不能据此推断其他文档的准确率。
