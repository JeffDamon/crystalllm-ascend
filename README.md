# CrystalLLM on Ascend

这是 [AlibabaResearch/CrystalLLM](https://github.com/AlibabaResearch/CrystalLLM) 的实验性昇腾移植，目标环境是 **Ascend 950DT、CANN 9.2.0、PyTorch 和 HCCL**。CrystalLLM 研究如何在较小的物理集群上复现大规模训练的一部分。沙箱进程运行真实的模型和优化器，辅助进程根据先前录制的执行记录，重现对端的通信和计算等待。

原有 `crystalllm run` 入口现在支持 `--backend hccl`，可启动同一个 Python 训练脚本执行 `baseline`、`capture` 和 `emulate`。在单机 8 张 950DT 上，已用小型因果 Transformer 完成真实梯度归约、录制和较少物理卡上的优化器更新，并逐步比较所有保留进程的参数和损失。原版图记录器、c10d trace、运行时 profiler 和计时器也已在 NPU 上生成并读回结果。另有双阶段流水线录制与共享辅助进程的回放实现。[昇腾运行手册](ascend/README.md)

| 想验证什么 | 入口 | 可观察的结果 |
| --- | --- | --- |
| 同一训练脚本在原始规模与缩卡执行时的差异 | `crystalllm run --backend hccl` | 真实文本下一词预测、逐步损失、更新后的每个参数、迭代耗时与误差 |
| 专家并行如何在减少卡数后交换 token | `--collectives mixed`、`tiny_moe.py` | 通过物理 HCCL 组发送和返回变长分片，逐步核对保留 rank 的路由、梯度和参数 |
| 记录原项目格式的计算和归约执行图 | `baseline --profile-dir` | 上游记录器直接生成图、c10d 记录、NPU 事件时长 |
| 训练回放能否还原沙箱的更新 | `crystal_ascend.workload` | 基线、录制和回放使用相同输入。逐步比较激活、梯度与更新后参数的 SHA-256 |
| 多个训练沙箱能否共用一张辅助卡 | `crystal_ascend.compact_pp` | 每条流水线保留第一段，单个辅助 rank 顺序服务所有沙箱，逐步核对录制时的指纹 |
| 减少归约进程后能否得到相同结果 | `crystal_ascend.reduce_proxy`、`crystal_ascend.sum_trace` | 用真实物理组执行 AllReduce。提供可逐字节核对的示例，以及接入训练脚本的 FP32 SUM 接口 |
| 回放对时间和显存有什么影响 | `crystal_ascend.report` | 每个沙箱 rank 的迭代中位数、P95、分方向通信 P95、NPU 已分配和预留显存峰值 |
| 如何用上游工具分析这次运行 | `crystal_ascend.graph_export` | 将各 rank 的执行区间、通信对端及依赖导出为上游 CrystalGraph 可加载的文件 |
| 运行前驱动栈是否可用 | `crystal_ascend.preflight` | 检查 CANN 版本、可见 NPU 数、HCCL 动态库及 PyTorch 后端 |

## 在单台 8 卡机器上开始

在已经激活配套 CANN 和 TorchNPU 的 Linux 环境中，从仓库根目录执行。脚本先以 8 卡分别运行基线和录制，随后以较少卡回放。

```bash
python -m pip install --no-deps -e ./ascend
python -m crystal_ascend.preflight --expected-cann 9.2.0 --min-devices 8
bash ascend/run_native_lm.sh runs/lm --steps 12 --warmup-steps 2 \
    --seq-len 32 --width 64 --heads 4 --batch-size 4 --accum-steps 2
```

8 卡实验、缩卡回放、双机放置和各输出文件的含义见[昇腾运行手册](ascend/README.md)。上游论文、CUDA/NCCL 实现和原始复现实验分别见[上游项目说明](README.upstream.md)和[上游 artifact 指南](README.artifact.md)。

## 来源和许可

本仓库从上游提交 [`79d7eb7`](https://github.com/AlibabaResearch/CrystalLLM/commit/79d7eb7b140bfafb5df4ec179ee690b964646aa6) 派生并保留其 Git 历史。CrystalLLM 代码采用 [MIT 许可证](LICENSE)，随仓提供的 NCCL 源码见[其许可证](nccl/LICENSE.txt)。
