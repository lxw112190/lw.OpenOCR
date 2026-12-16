# REC-CTC 参考契约

来源为 model-lock.json 中的 modeling_openocrv2_rec_ctc.py，版本 8737eab。下列行号指该版本。输入、字典和权重均保持原样。

## 输入和批次（401–450、485–488、534 起）

BGR uint8 HWC，任一边小于 2 则替换为 4×4 全白，通道逆序成 RGB。按 Python round(W/H) 最近偶数取整并夹到 1…20。前四档 (W,H) 为 (64,64)、(96,48)、(112,40)、(128,32)，其余为 (32r,32)。对完全相同的 (H,W) 分组，按元组升序、组内保持输入序，每 32 个切逻辑批，再每 8 个切微批，最后按原索引回填。该版实现没有跨尺寸补零。Pillow BICUBIC 在 uint8 上缩放，转 CHW FP32 后依次除以 255、减 0.5、除以 0.5。

## 编码器（9–275）

- pope 两层 3×3、步长 2、padding 1、无偏置，通道 3→64→128。每层后接推理 BatchNorm2d 和精确 GELU。
- stage 0 为 6 个 local 后接 128→256 下采样，步长 (1,1)。stage 1 为 2 个 local 和 4 个 global 后接 256→384，步长 (2,1)。stage 2 为 6 个 global。下采样用有偏置 3×3 padding 1，转 NHWC 做通道 RMSNorm，再回 NCHW。stage hook 取下采样后输出。
- local（93–108）为 7×7 depthwise，padding 3，NHWC LayerNorm，Linear C→4C，GELU，Linear 4C→C，转回 NCHW 加残差。
- global（44–90、110–146）按行优先铺为 BNC，RMSNorm 后有偏置 QKV，重排到 3×B×heads×N×32。两级分别 8 和 12 头。Q、K 做交错偶奇对旋转，前 8 对编码行，后 8 对编码列，频率 10000^(-2i/16)。无 mask，注意力缩放 1/√32。拼头投影加残差，RMSNorm 后加 SwiGLU 残差。SwiGLU 为 W2(SiLU(W1x) × W3x)，无偏置，隐藏宽度按 2.67C 向下对齐 64，分别 640、1024。两类归一化 epsilon 均 1e-6。

## 输出（32–42、277–321、323–392）

沿高度均值，384→256 无偏置投影和 Hardswish。decoder.fc 有偏置，输出 [B,W/4,19685] logits，softmax 在类别轴。取最大概率和首个最大索引。保留非零且不同于前一原始索引的帧，按原字典拼接，分数为保留帧概率均值，空串无保留帧时为 0。

还需执行 _clean。周期 1…3 的末尾重复至少 4 次、覆盖至少 8 个码点且占比 ≥60% 时折叠最长重复段，平局保留较短周期。折叠后去空白长度小于 2、全空白、或分数低于 0.5 且无字母数字时输出空串。正常输出保留原空白。recognize 吞掉的异常会产生 NaN，参考脚本将其判为失败。

## 整图 DET

det-lock.json 与 REC 同一 revision，modeling_openocrv2_det.py 第 13–130 行定义双组 DCNv2，偏移按 [2,9,2] 的 y/x 交错顺序，mask 按 sigmoid 调制。第 198–440 行为 HGNetv2 B4、两级适配器、neck 和有效 head。只读取原始 Safetensors。det_schema.inc 为开发期形状契约，不含权重。

第 441–602 行定义左上对齐 1600 的 PIL bilinear、归一化后补零、两个 sigmoid 的乘积大于 0.2、最多 2000 个候选、14×28 basis、AABB NMS 0.5 及最短边 4。按内容范围裁剪后除以实际双轴比例。第 623–690 和 908–975 行定义最小面积矩形、透视三次插值及高宽比 ≥1.5 逆时针旋转。默认按四点框首点 y、x 排序。不启用可选去重和多栏排序。原生几何和重采样与 OpenCV 有浮点及插值量化差异，不保证分数逐位一致。

## REC-AR

锁定 ar-lock.json 所列源码、字典、配置和权重。与 CTC 共用预处理和编码器计算逻辑，权重独立，末端不做高度池化。每行视觉序列为 (H/8 × W/4) 个 384 维向量。每层预计算视觉 K/V。解码器 2 层，每层 12 头，每头 32 维。按 RMSNorm、带一维 RoPE 的自注意力、跨注意力和 SwiGLU 计算，各子层都有残差。逐步缓存自身 K/V，投影输出 19685 类。从 19685 开始，0 停止，19686 为填充。遵循源码实际生成上限 200，不做 CTC 去重，按非结束 token 平均置信度并清理退化循环。空序列分数返回 0。

生成参考数据（输入为整图、输出目录、单行图），然后重新配置 CMake 以注册测试。以下命令在已安装参考依赖并取得锁定模型的开发环境运行。

```powershell
python reference/pytorch/full.py build/page/page.png build/ar build/line.png --ar
python tools/model/ar_schema.py
cmake -S . -B build/win-x64
cmake --build build/win-x64 --config Release --parallel
ctest --test-dir build/win-x64 -C Release -R '^ar_' --output-on-failure
```
