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
