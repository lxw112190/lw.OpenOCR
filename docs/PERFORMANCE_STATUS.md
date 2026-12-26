# 2026-12-16 Windows x64 CPU 第一轮

main 基于 v1.0.0 / 9b178f30b001d4041b11519cb75eea76debd16c9。开发版 SHA-256 为 441c050bde7ad5156c8138aa7139ed9d1d4f08ff48158477c25824d6934d7004。原版 DLL 为 3ca7335331bcb41a7c7442d43bc25825b0493cd6262d6ae1d4397660cdf5af39。官方模型版本 8737eab03a270d2707c0b8ae7ad62b21b55650c7。详见 [性能与复测](PERFORMANCE.md)。

## 实现

- P0 的生产 C ABI 驱动、离线样本生成、配对计时、哈希及逐项比较。每个进程保存 JSON，汇总 CSV。已有阶段计时可用。完整独立算子 profiler 仍待实现。
- C1 将模式与 ISA 解耦。AUTO、强制标量、强制 AVX2，SSE2 作为 x64 回退。增加 CPU ISA 查询，保留 ABI 1。SDK 支持选择和查询，Studio 可为单行调整线程。仅 AVX2 翻译单元启用 /arch:AVX2。dumpbin 检查乘加分离。
- C2 在加载时准备 REC Stem、DET 卷积与 BN 参数。CPU 准备完成后释放原始权重映射。按实例复用线程池，单行并行计算大矩阵和注意力，多行按行调度，防止嵌套超预算。缓存 RoPE 三角函数表。48×64 分块试验未见稳定整页收益，已移除。工作区规划尚未完成。
- 测试和打包支持 NativeDir，避免开发版混入旧 DLL。旧版验包脚本检查 cpu-scalar 导致首次验包失败，已改为校验 cpu-auto，重新打包通过。

## 本地验证

- python tools/model/verify.py --runtime-only --full --ar 通过。MSVC 19.40 Release 基线和候选分别位于 build/perf-base、build/perf-cpu。ctest --test-dir build/perf-cpu -C Release --output-on-failure 通过 12/12。包含策略静态断言、线程池异常与重入、ABI、批量和整页 CTC / AR 参考测试。
- tools/perf/run_ab.py 输出 build/verified-1、verified-4、verified-page。原版与候选三档单行、整页样本逐项一致。4 线程对比候选 AUTO 和显式 AVX2。build/verified-grid 覆盖 20 个宽高比各 3 个输入，与仅改策略的 C1 版对拍通过。build/verified-ar 单行强制标量与 AVX2 对拍通过。
- tools/perf/fixtures.py 基于本地商品页和仓库测试行生成 20 张页面，包含缩放、旋转、模糊、空白、稀疏及多行。build/perf-base/page-20.json 与 build/perf-cpu/verified-20.json 配置、输入和 283 个区域的文字、置信度、顺序和坐标逐项一致。两次运行的后台负载不同，仅作回归验证。
- dotnet build src/dotnet/lw.OpenOCR.sln -c Release 和 InteropSmoke --ar 通过。dotnet run --project tests/dotnet/Measure -c Release -p:NativeDir=<Release目录> -- stress models/OpenOCRv2 tests/fixtures/line.ppm build/perf-cpu/stress.json 完成 1000 次，结果稳定。预热后至结束私有提交增加约 2.8 MiB，峰值工作集保持 195.3 MiB。该数据不能排除长期内存增长。
- tools/package.ps1 -Model models/OpenOCRv2 -IncludeModels -TestImage build/line.png -NativeDir build/perf-cpu/Release 通过。verify-offline.ps1 -Full -Ar -LinePpm tests/fixtures/line.ppm -ExpectedText 纯臻营养护发素 -DesktopSample 通过。应用和 SDK 的 DLL 与测量文件 SHA-256 一致。未发布。

## 未完成和下一步

1. NOT_RUN：独立 1000 行人工标注、100 页、30 行 AR、非 AVX2 机器、Linux sanitizer、Vulkan 硬件与远端 CI。样例回归不能代替精度验收。
2. 分开统计 DET 主干、DCN、检测头、跨行 REC 的墙钟与分配量。整页速度暂按持平，优先减少跨行负载不均和重复工作区分配。
3. 继续跟踪预打包的私有内存和加载代价。记录实际 CPU 温度与时钟后扩大配对轮数，CPU 验收前不启动 Vulkan 性能阶段。

## 2026-12-16 整页 CPU 第二轮

基线 cf37a65，候选 DLL SHA-256 为 ff7c9da29dba33a772db43a21aa1cf0ed60d4e4efc055524d569ab18d8b106e9。检测的 NHWC 内部窗口按行复制，边界、拼接和 DCN 保留原路径。AVX2 向量化 BN 和注意力归一化，四个查询复用同一组值。保留 FP64 求和及原始归约顺序。

同机 500×500 商品页，16 行，FP32 AUTO，8 线程，完整 CTC。每进程冷启动后预热 1 次、测量 2 次，三轮 AB、BA、AB。各轮基线和新版分别为 3120.75 / 2912.55、3244.05 / 3103.59、3215.78 / 3041.43 ms。配对加速比中位数 1.057×。进程峰值工作集中位数从 397.1 增至 399.3 MiB。短样本结果仅适用于本次环境。

```powershell
python tools/perf/run_ab.py --base build/perf-cpu/cf37a65.dll --candidate build/perf-cpu/Release/lw_openocr.dll --mode full --threads 8 --warmup 1 --iterations 2 --rounds 3 --output build/whole-1 build/page/page.ppm
```

cmake --build build/perf-cpu --config Release --parallel 及 ctest --test-dir build/perf-cpu -C Release --output-on-failure 通过 12/12，新增注意力标量对拍。build/perf-cpu/verified-20.json 与 whole-20.json 共 20 页 283 个区域逐项一致，回归时有并发负载，不比较耗时。InteropSmoke --ar、tools/package.ps1 -IncludeModels、verify-offline.ps1 -Full -Ar -DesktopSample 与 ZIP 校验通过。未运行远端 CI 和 Vulkan。下一步分段测量 DET 主干、DCN 和检测头，扩大整页配对样本。

## 2026-12-16 整页 CPU 第三轮

DET 卷积输出按真实生命周期复用，跳过完全覆盖输出的清零，限制阶段间缓存，融合 AVX2 稠密卷积与 BN，残差按行并行。REC 每行复用编码块临时向量，CTC 大词表投影按 128 KiB 权重分块，保留原 FP32 累加顺序。第一版缓存峰值达 485.7 MiB，缩短保留期后对 cf37a65 三轮配对从 397.9 降至 392.9 MiB，速度 1.275×。对 v1.0.0 另三轮 1.206×，私有内存增加 29.3 MiB，加载多 38.5 ms。完整命令及说明见 docs/PERFORMANCE.md。

独立诊断构建的最后一次请求 2034.11 ms，DET 1007.97 ms（骨干 855.17，含适配器 160.06、DCN 卷积 69.39；检测头 66.27），REC 1014.10 ms。8 线程跨行任务合计 7762.13 ms，占用率 95.68%，各线程尾部等待 0～105.8 ms。线性层、Attention、GELU、SwiGLU 各线程累计 3430.59 / 2748.52 / 504.18 / 302.70 ms。相对本轮内存复用前的诊断构建，累计请求分配 2973.98 → 1524.85 MiB，行任务 1452.9 → 294.27 MiB。统计包含嵌套耗时，不能直接相加。

实际运行 cmake --build build/perf-cpu --config Release --parallel、ctest --test-dir build/perf-cpu -C Release --output-on-failure 通过 12/12。python build/perf-compare.py whole-5 whole-5v1 和 python build/perf-compare.py build/perf-cpu/final-20.json 通过，20 页 283 条结果与 v1.0.0 一致。未重新打包、未跑 GPU 或远端 CI。16 行分 9 种尺寸，可同尺寸配对 4 组。下一步验证独立注意力边界下的跨行 GEMM 合批，分别测 QK、Softmax、PV。FMA 有舍入差异风险，未启用。GELU 和 SwiGLU 仍走原精确函数。

## 2026-12-16 | 8a1d0b5 后续整页优化

分层累加 DET 聚合投影、共用请求内存、分块执行 DCN 扩展和残差、并行池化及 AVX2 采样。REC 大投影按 48 行分块，下采样按 24 行收集，保留 FP32 归约顺序。新增 AVX2 分块尾部、池化边缘和采样对拍。注意力增加 QK、Softmax、PV 分段计时。未更换模型、字典、预处理分辨率、C ABI。

实际运行 cmake --build build/perf-cpu --config Release --parallel、ctest --test-dir build/perf-cpu -C Release --output-on-failure（12/12 通过）、cmake --build build/trace --config Release --target lw_openocr --parallel、python tools/perf/summarize_trace.py build/trace/next5.csv --threads 8 和 tools/perf/run_ab.py，具体命令和环境见 PERFORMANCE.md。500×500 商品页 8 线程 1924.50 → 1804.58 ms，峰值工作集 392.4 → 355.9 MiB，结束私有内存 140.7 → 142.1 MiB。

20 页（含合成页）共 283 个区域，8 线程逐页交替，首轮总计 33.55 → 30.80 秒，反向轮 33.92 → 31.70 秒。两轮总耗时比 1.080×，逐页两轮速度比取中位数后 20/20 页加快。逐项核对文本、分数、多边形和四边形一致。这是回归一致性检查，不代表有人工标注的识别准确率。

首次多页测试与 CTest 重叠。单独整批执行时，基线两轮 35.76 和 58.94 秒，时序波动明显。新增 `--interleave` 选项，让两个独立进程分别保持模型，每页串行测量，逐页及逐轮交换顺序，以缩短同一页两次测量的间隔。两进程同时驻留时系统内存总需求更高，表中单图内存沿用原有独立进程测法。

本地 FMA 数值试验未满足逐项一致，不进入默认路径。未运行远端 CI，未更新安装包。下一步继续优化保留精确舍入顺序的 Softmax 与大投影。

## 2026-12-16 | AVX2 指数函数

基线 03c8dd6。Windows x64 静态 MSVC CRT 的 Softmax 和 SwiGLU 引入四路 FP64 范围缩减与多项式求值，对接近 FP32 舍入中点和范围外的输入调用标准库。保留 FP64 求和顺序及原始 GELU，直接用双精度 erf 替换未通过数值对拍。

20 页回归集含合成页，8 线程，40 次逐页配对有 36 次加快。逐页两轮速度比取中位数后 19/20 页加快，page-00 为 0.952×。首轮总耗时 61.29 → 57.52 秒，反向轮 58.20 → 56.45 秒，两轮合计 119.50 → 113.97 秒（缩短 4.62%）。两轮峰值工作集平均 399.4 → 398.3 MiB，结束时私有内存平均 180.5 → 184.5 MiB。283 条结果的文字、分数和坐标逐项一致。该检查验证输出一致性，未重新测量真实标注上的 CER。

商品页单独重复 12 次，速度比中位数 1.048×，但总耗时 32.24 → 32.81 秒，未确认该页稳定提速。下一步针对 page-00 和商品页复查长尾，进一步测量大投影及精确 GELU。

实际运行 cmake --build build/perf-cpu --config Release --parallel，ctest --test-dir build/perf-cpu -C Release --output-on-failure 原有 12 项通过。注册新测试后单独运行 ctest --test-dir build/perf-cpu -C Release -R avx_exp_crt_parity --no-tests=error -V，6.52 秒通过，[-80,80] 内 2,235,564,034 个 FP32 位模式零差异。DLL 哈希未变。python tools/perf/run_ab.py --interleave 命令见 PERFORMANCE.md。未运行远端 CI、GPU 和重新打包。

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

## 2026-12-17 | cbed610 后的 x64 整图实验

- 已完成独立 Strict / Fast 构建、显式 AVX2 FMA、DET 卷积归一化融合、同尺寸 CTC 双行合批和窗口计数。官方模型、字符表、分辨率、公开 ABI 不变。默认 Strict，Fast 与双行均关闭。
- 使用 cmake --build build/<配置> --config Release --parallel 和 ctest --test-dir build/<配置> -C Release --output-on-failure。Strict 和 Fast 各 13/13 通过。pair 的 pair_isolation、rec_boundaries、full_page_parity 3/3 通过。python tools/perf/test_score_receipts.py 2/2 通过。首次 Fast 的线程差异已修正；ABI 样例仅 Fast 跨标量允许 1e-5，实测差 3.73e-8。
- python tools/perf/run_ab.py --interleave 严格配对 20 页两轮，cbed610 相对 v1.0.0 和 cf37a65 累计 1.369×、1.357×。Fast 对 Strict 1.104×，两轮文本一致，38/40 对存在分数或坐标差异。python tools/perf/score_receipts.py 对 24 张 SROIE 收据测得原文 CER 31.82%、整行 59.16%、匹配 IoU 0.830222，两版本一致。单轮 Fast 1.064×，全部预测最大 REC 分差 0.003856。
- 未达推广条件。双行按负载调度 0.991×，强制 0.897×，在线 Softmax 原型约 0.29×。GELU 插值未接入，随机纹理窗口零命中略慢。下一步针对 DET stages_2 聚合投影复测缓存分块和线程利用率，补独立中文长行与密集页、业务置信度阈值和跨 CPU 验证。命令、输入、哈希及局限详见 docs/PERFORMANCE.md。

## 2026-12-17 | x64 聚合投影和八查询 Softmax

- DET 分块与动态调度、八路指数和 FP64 归一化均为独立实验选项，预设关闭。新增 det_balance 分层占用、尾差及测试。官方资源和 ABI 未改。
- cmake --build build/<配置> --config Release --parallel，ctest --test-dir build/<配置> -C Release --output-on-failure，perf-cpu（重建 2c14d59ce219）、tiles、soft 各 13/13 通过。python tools/perf/test_trace_balance.py 2/2 通过。git diff --check 通过。
- python tools/perf/run_ab.py --interleave 两轮 20 页，上一节 Strict 43facd879fe9 → soft 组合候选 1.189×，40/40 加快，文本一致，峰值工作集 +0.50 MiB。Fast → tiles 1.022×，逐项相同。Fast → soft 1.084×，负载有波动。24 张 SROIE Fast → soft 单轮 1.088×。python tools/perf/score_receipts.py 核对 1503 条预测文字一致，CER、整行准确率不变。详见 PERFORMANCE.md。
- 未通过默认推广验收。对 Strict 的最大 REC 置信度差 0.00385 左右，需补中文密集页、阈值附近样例及不同 CPU。下一步单独配对 tiles 和 soft 以隔离归因，并复测真实业务集。未运行远端 CI。

## 2026-12-17 | 对比最新 WinForms 体验包的整图实验

- 新增 LWOCR_STREAM_FFN、LWOCR_STREAM_DET、det.residual_projection 统计和逐框比较工具。两开关默认关闭，体验包不变。近似激活在旋转页超出 1e-5 诊断目标，已移除。
- cmake --build build/ordered --config Release --parallel、ctest --test-dir build/ordered -C Release --output-on-failure 13/13 通过。python tools/perf/test_rec_rounding.py 2/2 通过。run_ab.py --interleave 相对 bbe77c25ae5e 20 页 1.013×、24 张收据 1.031×，逐项一致。score_receipts.py 与 check_rec_rounding.py --max-delta 0 核对 1503 条预测一致。
- 未达大幅提速目标，收据结束私有内存高 20.5 MiB。下一步评估 REC 跨层调度、矩阵权重流量和线程缓冲保留，独立验证不同 CPU 与中文样本。详细复测步骤见 docs/PERFORMANCE.md。本轮未重新打包、未推送。

## 2026-12-17 | Vulkan 整图投影融合

- Wide 融合卷积后的 BN、ReLU 和残差，Wide 与 Vector 支持原位残差与 SwiGLU，覆盖编码器和 AR 单 token 投影。未改 CPU、权重或分辨率。
- cmake -S . -B build/vkbench -G "Visual Studio 17 2022" -A x64 -DLWOCR_ENABLE_VULKAN=ON 和 cmake --build build/vkbench --config Release --parallel --target lw_openocr 成功。
- python tests/parity/vulkan.py --dll build/vkbench/Release/lw_openocr.dll --repeat 2 --index 1 和 --index 0 两卡均通过全部五种模式。相对 8a42f3b，样例整图延迟下降 3.5%～4.7%。详见 docs/PERFORMANCE.md。
- 尚未验证多页语料、显存峰值及其他驱动。下一步分析 DET 和 AR 剩余独立 dispatch 的 GPU 时间。

## 2026-12-17 | Vulkan 窄通道分块

- 在上一轮融合基础上新增 Narrow，16～32 输出通道的对齐投影采用 32×32，其他宽投影保持 64×64。共享 projection.glsl，检测头两次 ReLU 在写回时执行。
- cmake --build build/vkbench --config Release --parallel --target lw_openocr 成功。python tests/parity/vulkan.py --dll build/vkbench/Release/lw_openocr.dll --repeat 2 --index 1 和 --index 0 均通过五模式。git diff --check 通过。
- 同机交替对照相对上一轮整图延迟降低 1.6%～3.9%。未保留核显回退的插值融合或收益不稳定的 RGB 首层。未测多页、显存及其他驱动。下一步用 Vulkan timestamp 区分检测计算、传输和等待。

## 2026-12-17 | Vulkan 检测候选压缩与输入提交合并

- 输入通过同一命令缓冲区复制并计算，去掉每张图及每行 REC 输入的一次独立队列提交与 Fence 等待。模型加载不变。
- Compact 按有效内容区域过滤，任一 logit 小于 -1.39 时 sigmoid 必低于 0.2。保留原始 FP32 值，由 CPU 计算分数、按分数降序和像素索引升序排序、取前 2000、重建多边形并执行 NMS。正常回读 278532 字节，原为 10240000 字节。超过 4096 条时另行回读全图，不截断。
- cmake --build build/vkbench --config Release --parallel --target lw_openocr 成功。临时将容量设为 1，RTX 4060 上 --index 1 --modes 23 --repeat 1 通过，已恢复 4096 并重编。首次 CPU 检测为 0 行，修正 Arena 存储访问后 python tests/parity/vulkan.py --dll build/vkbench/Release/lw_openocr.dll --cpu --modes 235 --repeat 1 通过。
- 同一脚本 --index 1 和 --index 0 各 --repeat 2 五模式通过，git diff --check 通过。相对 a66e316，独显整图 CTC / AR 耗时下降 17.0% / 13.3%，核显 9.9% / 1.9%。未测大语料、显存或纯 CPU 构建，下一步测试跨行批处理与分阶段 GPU 时间。

## 2026-12-17 | Vulkan 双行 CTC

- micro_batch >= 2 时组合同尺寸 CTC 行。矩阵投影共用一次调度，空间卷积、RoPE、池化和 CTC 去重独立。Tile 按 (line, head) 隔离 QKV、分数及输出，按行数缩小查询块以保持分数临时区上限。奇数尾行、工作区不足或 micro_batch=1 走单行，AR 保持逐行。
- cmake --build build/vkbench --config Release --parallel --target lw_openocr 成功。python tests/parity/vulkan.py --dll build/vkbench/Release/lw_openocr.dll --repeat 2 分别指定 --index 1 和 --index 0，五模式通过。新增文字与白图正反序、奇数尾行对单行文本和置信度检查。git diff --check 通过。
- 500×500 样例 16 行，--modes 3 --repeat 5，build/vkbench/prepair.dll 为本地上一轮候选（含检测压缩），按基线、候选、候选、基线独立启动，去掉首次后取中位数再平均。日志 build/vkbench/pair-*.log。每图调度 3378 → 2866。尚未评估多页或显存峰值。下一步检验密集文本及长行收益。

## 2026-12-17 | CPU 稀疏轮廓回归与 AVX2 Attention 尾块

- 两个单通道分类卷积共用打包面板。按原阈值和排名取最多 2000 个候选后再计算 14 个轮廓系数。AVX2 QK 支持剩余键，最后一个查询块向前滑动，Softmax 不补零。新增 9、15、140 键测试。通用查询转置无稳定收益，已撤掉。
- cmake -S . -B build/cpu-sparse -G "Visual Studio 17 2022" -A x64，cmake --build build/cpu-sparse --config Release --parallel，ctest --test-dir build/cpu-sparse -C Release --output-on-failure 最终通过 13/13。初次编译 lambda 常量维度错误已修复。重建 build/vkbench 并用 tests/parity/vulkan.py --index 1 --modes 3 --repeat 1 验证 16 行。
- 严格 FP32 的 20 页整图逐项一致，均值 1982.59 → 1973.35 ms，下降 0.47%，13 页更快。40×112 单行 128.10 → 107.32 ms，下降 16.22%。整图未达到显著加速。未测 Fast FP32 或其他 CPU。下一步按实际文字行尺寸分布复测并分析宽投影。

## 2026-12-18 | CPU 整图检测优化

- 在 v1.1.0 基础上增加 AVX2 稀疏通道投影、6 组权重复用、检测头有效区域计算及稀疏内核对照测试。保留官方权重、分辨率、阈值、REC 和 C ABI。
- `cmake --build build/cpu-1218 --config Release --parallel` 成功，`ctest --test-dir build/cpu-1218 -C Release --output-on-failure` 通过 13/13。用 `python tools/perf/run_ab.py --interleave` 进行 8 线程整图测试，20 页两轮平均耗时下降 8.36%，24 张 SROIE 单轮下降 3.28%，输出逐项一致。收据首次变慢的 3 张另测两轮均加快，保留首测。另测 10 张边界裁图，DET 输出一致。
- `check_rec_rounding.py --max-delta 0` 通过。首次运行 `score_receipts.py` 缺少 Shapely，添加本机已有的 build/perf-py 到 PYTHONPATH 后通过。CER、整行准确率和框 IoU 不变。详见 [性能记录与命令](PERFORMANCE.md)。
- 未运行远端 CI、Fast FP32 或 Vulkan 测试。下一步优先分析密集页的 REC 编码器和跨行调度，以及不同 CPU 的稀疏投影阈值。

## 2026-12-18 | x64 CPU REC 投影和 Attention

- 新增 6×16 AVX2 投影、偏置合并、CTC 直接写入、16 查询 QK 和严格 Softmax 合并循环。新增条带边界、奇数输出步长及双组查询独立性检查。官方模型、CTC 解码、DET、公开 ABI 不变。
- `cmake --build build/cpu-1218 --config Release --parallel` 和 `ctest --test-dir build/cpu-1218 -C Release --output-on-failure` 通过 13/13，含本机静态 CRT 指数穷举零差异。另用 `cmake --build build/pair --config Release --parallel --target pair_isolation rec_tests` 和 `ctest --test-dir build/pair -C Release -R "pair_isolation|rec_boundaries" --output-on-failure` 通过 2/2。
- 对 bf452c4 用 run_ab.py 做两轮严格配对。单行 CTC 平均减少 4.32%，8 线程 20 页整图减少 1.56%。24 张收据整体持平，峰值工作集增加 1.09 MiB。两组预测均逐项一致。详见 [性能与复测](PERFORMANCE.md)。
- 尚未验证其他 CPU、Fast FP32、Vulkan 或远端 CI。下一步优先在固定负载环境测多线程宽投影的权重带宽与各线程等待时间，密集页收益仍未确认。

## 2026-12-19 | CPU 整图跨批调度与并行裁剪

- 调整 AVX2 投影分块与累加器清零，向量化二维 RoPE，提前释放编码器临时缓冲区。多线程 CPU CTC 默认最多同时调度 128 行，保持每个尺寸组的逻辑批限制和输出顺序。裁剪复用原有线程池，按像素预算分批。
- `cmake --build build/cpu-1218 --config Release --parallel` 成功，`ctest --test-dir build/cpu-1218 -C Release --output-on-failure` 通过 13/13。另在 build/pair 下执行 pair_isolation 和 rec_boundaries，2/2 通过。首次单独采集跟踪时遗漏 run_ab.py 的 --output，补齐后完成，95 条预测与基线一致。
- 相对 `bf452c4`，8 线程两轮整图对照中 20 页回归集平均耗时下降 5.20%，24 张 SROIE 收据下降 11.68%，峰值工作集分别增加 4.01、3.24 MiB。4 线程另测 4 张图，下降 6.58%。`check_rec_rounding.py --max-delta 0` 全部通过，`score_receipts.py` 的 CER、整行准确率与框 IoU 不变。详见 [性能与复测](PERFORMANCE.md)。
- 未运行远端 CI、其他 CPU、Fast FP32 或 Vulkan 验证。下一步聚焦宽投影的权重读取和中间激活分配，在同机交替测试下验证工作集和整图收益。

## 2026-12-19 | CPU REC 宽投影、缓冲区复用与分段解码

- 门控投影共享打包输入，按 K 顺序分块。复用 QKV、扩张和下采样工作区，AVX2 行级 CTC 每段最多 48 步，跨段保留解码状态。增加投影尾块、词表逐元素、跨段重复与空白、跨行复用测试。
- `cmake --build build/cpu-1218 --config Release --parallel` 成功，`ctest --test-dir build/cpu-1218 -C Release --output-on-failure` 通过 13/13。build/pair 下单独构建并运行 pair_isolation 与 rec_boundaries，2/2 通过。
- 以本地上一轮 DLL `bab779531a37` 对比 `ec418fb169ac`，两轮交替整图计时。8 线程回归集 20 页持平（+0.07%），24 张收据耗时减少 1.26%、峰值工作集下降 11.11 MiB。4 线程四张图耗时减少 2.69%。跟踪 95 行收据的单请求累计分配量从 1193.48 降至 507.00 MiB。
- 首次核验时 4 线程报告尚未生成，等待结束后重跑 `check_rec_rounding.py --max-delta 0`，六组均通过。收据原文 CER、整行准确率和匹配框 IoU 不变。详见 [性能与复测](PERFORMANCE.md)。
- 未验证远端 CI、其他 CPU、Fast FP32 或 Vulkan。下一步重点验证门控前馈层的跨行权重复用，使用整图墙钟时间判断收益。

## 2026-12-19 | 实验性 AVX2 REC 激活与 Softmax

- 五图双轮试跑中现有双行配置慢 3.54%，没有启用。6×16 面板合并调用慢 1.75%，已撤回。新增默认关闭的 `LWOCR_FAST_GELU`，让 `LWOCR_FAST_SOFTMAX` 可独立于全局 FMA 使用。新增 GELU 数值边界与 REC 置信度阈值检查。
- `cmake -S . -B build/gelu -G "Visual Studio 17 2022" -A x64 -DLWOCR_FAST_GELU=ON -DLWOCR_FAST_SOFTMAX=ON`，`cmake --build build/gelu --config Release --parallel` 成功，`ctest --test-dir build/gelu -C Release --output-on-failure` 通过 13/13。首次仅开启 GELU 的 abi_rec 测试在标量与 AVX2 的零容差比较处失败，调整为仅实验构建跨 ISA 沿用 Fast 的 1e-5 容差，同 ISA 仍精确比较。组合实验 ABI 用例分差 7.45e-9。
- `python tools/perf/test_rec_rounding.py -v` 通过 3/3。首次读取回归集第二轮报告时文件仍未生成，结束后分别核对全部六份配对报告。两轮 8 线程回归集耗时下降 6.55%，收据下降 10.20%，4 线程四图下降 10.44%。检测和文字逐项一致，REC 最大分差 9.18e-6，五档阈值均未改变判断。SROIE 标注评分不变。详见 [性能与复测](PERFORMANCE.md)。
- 默认构建 `build/cpu-1218` 的 rec_boundaries、abi_layout_errors、abi_rec 通过 3/3，三图 127 个区域与上一轮严格版完全一致。另建 `build/gelu-fma`，同时开启 FAST_FP32、FAST_GELU、FAST_SOFTMAX、STREAM_FFN，rec_boundaries 和 abi_rec 通过 2/2。
- 未做远端 CI、其他 CPU、Vulkan 或 GUI 计时。下一步优先增加独立中文真实长行、密集页与跨设备验证，在此之前保留默认 Strict FP32。

## 2026-12-19 | DET 连续相同区域复用实验

基线为 697cd56 的 Strict FP32 DLL（4fe064ea5388）。先试了稀疏掩码预判和归一化融合，五图 DET 均值从 680.13 增至 685.55 ms，已撤回。第二个候选（73121bc2778a）仅在线程负责的空间区间内复用相同投影，输入及先前通道部分和必须逐字节相同。首编遇到 avx_project_slice 声明顺序问题，调整定义位置后通过。实验最终放在 LWOCR_DET_FLAT_RUNS 下，默认 OFF。

| 8 线程，两轮交替 | 基线 ms | 实验 ms | 更快次数 | 峰值工作集 MiB |
|---|---:|---:|---:|---:|
| 五图仅 DET | 680.06 | 660.54 | 8/10 | 273.71 → 273.59 |
| 混合八图整图 | 2049.30 | 2054.62 | 7/16 | 375.88 → 375.84 |
| 长票据六图整图 | 3686.45 | 3722.58 | 0/12 | 392.39 → 392.46 |

混合组和长票据组 DET 阶段均值分别从 726.10 降至 710.78、758.30 降至 730.81 ms。整图分别慢 0.26% 和 0.98%，不启用。两轮各 302、481 个区域通过 check_rec_rounding.py --max-delta 0。两组有重叠。下一步优先复测 REC 激活加速在更多真实中文页上的表现。

构建与验证使用 cmake --build build/cpu-1218 --config Release --parallel 和 ctest --test-dir build/cpu-1218 -C Release --output-on-failure。实验候选通过 13/13。加开关后 ON、OFF 分别重建 lw_openocr 和 rec_tests，rec_boundaries 与 abi_rec 均通过 2/2，最后恢复 OFF。未跑远端 CI。

## 2026-12-19 | 中英混排 REC 实验复测

- 在 697cd56 上以 DET_FLAT_RUNS 关闭的 Strict DLL（6f4f33f95031）为基线。AVX2 查询 8×8 转置在五图两轮中从 2259.40 变为 2316.48 ms，仅 3/10 更快，已撤回。恢复后重新编译 build/cpu-1218 的 Release lw_openocr 和 rec_tests，ctest -R "rec_boundaries|abi_rec" 通过 2/2。
- 使用既有实验 DLL 4585d1ff2f2b（仅 FAST_GELU 和 FAST_SOFTMAX），8 线程整图交替两轮。按标注行数排序，从 lw-generated-ocr 的 100 张中等距抽 12 张合成图。24/24 对更快，均值 1333.00 → 1202.91 ms，耗时下降 9.76%。峰值工作集 400.77 → 400.25 MiB，结束时私有提交量 183.99 → 185.61 MiB。
- 两轮各 116 个预测框的文字、检测、顺序一致，最大 REC 分差 9.36e-6，通过 1e-5 和五档阈值检查。按页逐字匹配并保留重复次数，均命中 54/74 标注行，不验证顺序与坐标。原始标注为旋转后画布的轴对齐外接框，score_receipts.py 在 IoU ≥ 0.5 下仅匹配 14/74，原文 CER 187.51% 包含大量未匹配框的插入与删除，不能据此推断单行识别准确率。
- 尚未验证独立人工标注中文票据或远端 CI。下一步重点检查分行与旋转标注匹配，默认保持严格模式。

## 2026-12-25 | Vulkan FP32 整图投影与特征拼接

本地 Windows x64，基线 `3f74675`。500×500 样例 16 行，整图 CTC 耗时在 RTX 4060 Laptop 上下降 18.31%，在 Radeon(TM) Graphics 上下降 5.25%。整图 AR 分别下降 10.30% 和 3.69%。官方权重、输入尺寸、字符表、CPU 路径及 ABI 不变。

Release 构建成功，CTest 13/13。两块 GPU 的五种模式各运行两次通过，增加了同页 RGB 与带行填充 BGR 的逐项一致性检查。另用本地 build/mixed12 的 12 张中英混排合成图逐卡对比 CTC，每卡 116 行，文字、顺序、检测分、识别分、polygon 和 quad 与同卡基线完全一致。此项验证回归，不代表独立真实样本的准确率。未测峰值显存、其他驱动及远端 CI。

下一步优先分析 Radeon 宽投影的访存和 AR 逐 token 回读等待，并扩大真实文档回归集。 详见 [性能复测记录](PERFORMANCE.md)。

## 2026-12-25 | Vulkan 原图上传与 AR 分段回读

同机复测上一轮候选 DLL `8da4f159d987` 与本轮 `1027729a57c5`。500×500 样例 16 行，RTX 4060 Laptop 整图 CTC / AR 耗时分别下降 14.29% / 11.45%，Radeon(TM) Graphics 下降 16.15% / 12.77%。主要收益来自 DET 输入处理。

干净重建 Release 后 CTest 13/13。两块 GPU 均通过五模式测试。新增同图 3501×3201 带行填充灰度输入与超出上传容量的 RGB 输入对照，GPU 与 CPU 缩放路径的检测结果完全一致。另用本地 12 张中英混排合成图逐卡对比两版 CTC、AR，每卡每模式 116 行，文字、顺序、两项分数及 polygon、quad 完全一致。未测真实文档准确率、显存峰值及远端 CI。

下一步优先验证短行 AR 的额外解码成本，并测试更多真实照片、扫描件和不同分辨率。 详见 [配对计时](PERFORMANCE.md)。

## 2026-12-26 | Vulkan 编码器 QKV 融合与裁剪、缩放

Windows x64 Release，同一台机器对比上一轮本地 DLL `1027729a57c5` 和本轮 `eb9a5ef02f6b`。500×500 商品图，16 行。RTX 4060 Laptop 的整图 CTC / AR 耗时下降 7.18% / 4.30%，Radeon(TM) Graphics 下降 6.44% / 4.39%。

CTest 13/13，两块 GPU 都通过五模式回归。新增 40×112 和 32×640 两种网络输入的不同内容正反配对、奇数尾行和带填充 BGR 检查。12 张中英混排合成图，每卡每模式 116 行，新旧两版的文本、顺序、检测与识别分数、polygon 和 quad 完全一致。本地随机对照中 624 个裁剪块（9,369,929 像素）逐字节相同，1,269 次预处理（20,873,088 个 FP32 值）逐位相同。未测真实文档准确率、显存峰值及远端 CI。

下一步优先分析 AR 解码投影和 Radeon 的注意力耗时，并在真实照片、扫描件上复测。 详见 [配对计时](PERFORMANCE.md)。

## 2026-12-26 | Vulkan AR 双行解码与投影权重复用

Windows x64 Release，上一轮本地 DLL `eb9a5ef02f6b` 对比 `8ac4c209ec11`。500×500 商品图 16 行，整页 AR 在 RTX 4060 Laptop 上耗时下降 13.70%，在 Radeon(TM) Graphics 上下降 9.79%。另用 12 张中英混排合成图复测，平均每页分别下降 13.26% 和 10.03%。CTC 未见稳定收益。

Vulkan Release CTest 13/13、两卡五模式通过。批量回归覆盖 CTC 和 AR 的正反顺序、空白行、奇数尾行、极宽行和带填充 BGR，检查可合批时调度数确实减少。两卡强制单行 AR 另测通过。混排 12 页共 116 行，两卡逐模式对照新旧 CTC、AR 的文字、顺序、两项分数和 polygon、quad 完全一致。关闭 Vulkan 另建 CPU Release，abi_rec、ar_tokens_and_batch、ar_full_page 通过 3/3。未验证真实标注文档准确率、峰值显存和远端 CI。

下一步在真实扫描件上核对长短行混排收益，并单独排查 RTX 上的 CTC 小幅回退。 详见 [性能记录](PERFORMANCE.md)。

## 2026-12-26 | Vulkan 检测窗口复用与整图 Attention 分块

Windows x64 Release。以已推送的 `93adec6`（DLL SHA-256 前缀 `8ac4c209ec11`）对比本地候选 `58d426ce7e0d`。500×500 商品图 16 行，RTX 4060 Laptop 的整图 CTC / AR 耗时下降 9.92% / 7.43%，AMD Radeon(TM) Graphics 下降 7.08% / 6.34%。

Release 构建成功，CTest 13/13。两卡分别通过五模式回归。另用 12 张中英混排合成图，每卡每模式 116 行，对比两版 CTC 和 AR 的文字、顺序、检测分数、识别分数、polygon 及 quad，全部相同。混排图仅用于输出回归。未测真实标注文档准确率和显存峰值。

下一步扩大不同尺寸和真实文档的样本，测量新旧版的显存峰值与长行延迟分布。 详见 [性能记录](PERFORMANCE.md)。

<a id="v120"></a>

## v1.2.0 对比 v1.1.0 · Windows x64 整图识别

同机对照 v1.1.0 标签，12 页混排图上 RTX 整页 CTC / AR 耗时下降 40.13% / 37.46%，Radeon 下降 30.79% / 30.51%，CPU 8 线程下降 12.48% / 11.72%。RTX CTC 的 24 张收据平均耗时下降 33.82%。各组新旧输出一致。详见 [实测与方法](PERFORMANCE.md)。

v1.2.0 发布前已分别在干净的 Windows x64 Release 构建目录验证 CPU 和 Vulkan，CTest 各通过 13/13。RTX 4060 Laptop 与 AMD Radeon Graphics 分别通过五种模式的硬件对照测试。两个带模型的 ZIP 解压后均通过文件校验、WinForms 样例、CLI 单行 CTC 和整图 AR 测试。C# SDK 的 CTC 和 AR 批量测试通过。C ABI 保持版本 1。
