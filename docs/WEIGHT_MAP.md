# REC-CTC 参数索引

完整名称、dtype、shape、相对数据区的偏移见 [tensors.json](../reference/pytorch/tensors.json)。175 项中 173 项为 F32，2 项 I64 是 model.encoder.pope.{0,1}.norm.num_batches_tracked。参考模型严格加载全部键。原生推理不使用这两个训练计数器，不能忽略运行均值和方差。

| 前缀 | 用途 |
| --- | --- |
| model.encoder.pope | 两层 stem 的 OIHW 卷积、BN 参数和统计量 |
| model.encoder.stages.i.blocks.j | 局部 depthwise 和 MLP 或全局 QKV、注意力投影和 SwiGLU |
| model.encoder.stages.i.downsample | 步长卷积和 RMSNorm |
| model.encoder.last_stage_layer.last_conv | 高度均值后的 Linear |
| model.decoder.fc | 字典投影，权重按输出行存储 |

原生权重加载后，可运行 CTest 的 inventory 测试，对比 CLI 导出的索引与参考张量清单。
