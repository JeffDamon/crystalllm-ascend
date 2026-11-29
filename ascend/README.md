# 昇腾运行手册

从仓库根目录执行以下命令，每次实验使用新的输出目录。录制和回放需要相同的模型形状、随机种子、数据类型和软件栈。多机运行时，所有节点须能通过同一路径读写记录文件。

## 环境

目标系统为 Linux。针对 CANN 9.2.0，可采用 PyTorch `2.7.1`、`torch_npu 2.7.1.post11`、Python 3.10–3.12 和 NumPy。在机器上安装与具体硬件、架构和驱动配套的 CANN Toolkit 和算子组件，激活该安装的环境脚本，再安装本项目。使用已有训练环境的 PyTorch，可避免安装本项目时更换设备后端。[Ascend 官方版本配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)

```bash
python -m pip install --no-deps -e ./ascend
python -m crystal_ascend.preflight --expected-cann 9.2.0 --min-devices 8
```

预检会检查 NPU 枚举、CANN 版本及 HCCL 后端和动态库是否可用。实际进程之间的连通性由下面的分布式运行来验证。若只想运行 CPU 回归，在安装了 PyTorch、NumPy 和 Gloo 的环境中使用 `DEVICE=cpu` 或 `--device cpu`，可跳过 NPU 预检。

## 通过原项目入口运行训练脚本

在 8 张 Ascend950DT、CANN/HCCL 9.2.0、PyTorch 2.10.0 和 TorchNPU 2.10.0.post7 上实测。目标机器若有对应版本，无需重新安装 Toolkit。原入口会使用当前 Python 环境及仓库里的源码。

```bash
bash ascend/run_native_lm.sh runs/lm --steps 12 --warmup-steps 2 \
    --seq-len 32 --width 64 --heads 4 --batch-size 4 --accum-steps 2
```

这个实验训练一个字节级因果 Transformer。每个 rank 使用自己的文本分片，累积两个 microbatch 的梯度，执行同步 FP32 SUM，按原数据并行度取平均并执行带动量的 SGD。每次更新后，独立校验器加载全量参数，并比较保留 rank 的本地和全局损失。基线与回放使用同一个脚本、数据、随机种子和逻辑并行度。默认以 8 卡录制，以 5 卡和 2 卡回放；可通过 `LOGICAL_RANKS`、`REPLAY_RANKS` 调整。每次生成新的 `check-*.json`，记录容差、各步偏差和稳态耗时中位数。单机实测包括代理准备数据、通信和一致性检查的开销，随张量大小、磁盘和参与者数变化。

调用自己的脚本时，在初始化好训练环境的仓库根目录执行下列形式。选项 `--` 之后的参数交给训练脚本。录制与回放之间必须保持模型、输入和显式归约顺序一致。

```bash
entry=(bash crystalllm/scripts/crystalllm run --backend hccl)
train=(--train-script-path ascend/examples/tiny_lm.py)
"${entry[@]}" baseline --nproc-per-node 8 "${train[@]}" -- --output-dir runs/base
"${entry[@]}" capture --nproc-per-node 8 "${train[@]}" --trace-dir runs/trace -- --output-dir runs/capture
"${entry[@]}" emulate --nproc-per-node 5 "${train[@]}" --trace-dir runs/trace -- --output-dir runs/replay
python ascend/examples/compare_tiny_lm.py runs/base runs/replay
```

训练代码通过 `from crystalllm.integration.native import get_training_context` 获取 `ctx`。`ctx.rank` 和 `ctx.logical_world_size` 用于分片和梯度平均，`ctx.device` 指定本进程设备，`ctx.all_reduce(tensor)` 录制或回放显式同步 SUM。将每个迭代放入 `with ctx.step():`，即可在独立的 HCCL 基线作业中打开上游图记录和 NPU 事件计时。下例产生 `graph/`、`trace/` 和 `runtime_profiler/`。同步通信时长覆盖从发起到后续计算恢复的区间。

```bash
"${entry[@]}" baseline --nproc-per-node 2 "${train[@]}" --profile-dir runs/profile \
    -- --output-dir runs/profile-baseline --steps 4 --warmup-steps 1
```

### 专家并行与可变长度 AllToAll

```bash
EXAMPLE=tiny_moe LOGICAL_RANKS=8 REPLAY_RANKS="5 2" \
  bash ascend/run_native_lm.sh runs/moe --steps 8 --warmup-steps 2 --tokens-per-rank 17 --width 16
```

`tiny_moe.py` 在每个逻辑 rank 上训练一个专家，用固定哈希将文本 token 分派给专家。每个训练步有四次可变分片的 AllToAll，分别用于前向的 token 分发与结果返回，以及反向的梯度交换。缩卡后，保留 rank 之间仍直接通信，代理在同一个物理 HCCL 组中收发其他逻辑 rank 的分片。独立校验器检查每个保留 rank 的路由、本地损失、梯度和更新后权重。该示例的嵌入层、专家和分类头均为各 rank 本地训练，采用固定路由；可学习路由器、负载均衡损失和生产 MoE 模型需要另行接入。

自定义脚本在三个阶段都指定 `--collectives mixed`，可按相同顺序调用 `ctx.all_reduce(tensor)` 和 `ctx.all_to_all_single(output, input, output_split_sizes=..., input_split_sizes=...)`。AllToAll 支持连续 FP32 张量，各 rank 的行宽相同，首维和各对端分片行数可变，可包含零长度分片。录制文件 `collective_trace.json` 保存操作序列及分片矩阵。缺席 rank 之间的通信由录制数据表示。原版图和 NPU 事件的 `--profile-dir` 选项当前覆盖 SUM 基线。

## 流水线训练与回放

```bash
# 单机 2 进程。依次运行基线、录制、回放、报告和图导出
bash ascend/run_pp.sh runs/pp2

# 单机 8 进程，运行四条相互独立的双阶段流水线
NPROC_PER_NODE=8 bash ascend/run_pp.sh runs/pp8 --steps 12 --warmup-steps 2
```

每两个相邻 rank 构成一条流水线。偶数 rank 跑第一段稠密模型并发送激活，奇数 rank 跑第二段模型并返回真实梯度。录制时保存每个 microbatch 的输入摘要、返回梯度和第二段前向与反向的计算耗时。回放时，第一段继续运行前向、反向和 SGD，辅助进程按记录等待并通过通信后端返回梯度。八卡运行产生四条独立的流水线，每条更新自己的参数。

| 路径 | 内容 |
| --- | --- |
| `baseline/`、`capture/`、`replay/` | 每个 rank 的逐步结果、通信顺序、执行区间、时间和显存峰值 |
| `trace/` | 已完成录制的清单和逐 microbatch 梯度等回放数据 |
| `report.json` | 基线与回放的逐 rank 正确性、时间和显存对照 |
| `graph-baseline/` | 能由上游 `CrystalGraphBundle.load` 加载的图、时长和组成员信息 |

默认报告对沙箱的每一步进行 SHA-256 校验，包括预热步。中位数和 P95 仅统计预热后的步骤。计时包含通信中等待对端的时间。NPU 的已分配和预留峰值来自 TorchNPU 分配器，评估包含 HCCL 缓冲区的整卡 HBM 用量还需设备侧测量。CPU 路径的显存字段为 `null`。默认通过表示数据校验及报告结构检查通过。需要时间精度作为验收条件时，可按实验标准传入误差百分比，例如对**每个**沙箱 rank 限制迭代中位数和 P95 的相对误差。

```bash
python -m crystal_ascend.report runs/pp8/baseline runs/pp8/replay \
    --max-median-error-pct 10 --max-p95-error-pct 15
python -m crystal_ascend.graph_export --run-dir runs/pp8/replay --output runs/pp8/graph-replay
```

图中时长来自进程本地测得的执行区间，通信时间含阻塞等待。导出器复用本仓中的上游规划器，并保留各 rank 的发送/接收配对。`groups/` 保存进程组成员元数据。完整的上游 CUDA 或 NCCL 回放还依赖其他事件和运行时组件。

### 多条流水线共用一个辅助进程

上面的 `runs/pp8/trace` 包含 4 条流水线的录制。可以保留 4 个训练沙箱，将它们的对端合并到同一个辅助进程，总共占用 5 张卡。命令会从录制清单读取设备、模型、步数和精度设置。

```bash
torchrun --standalone --nproc-per-node=5 --module crystal_ascend.compact_pp \
    --trace-dir runs/pp8/trace --output-dir runs/pp8/compact5
```

物理 rank 0–3 分别执行原逻辑 rank 0、2、4、6 的真实模型和优化器，物理 rank 4 轮流接收它们的激活并返回所记录的梯度。各沙箱逐步校验录制时的指纹。单个辅助进程会引入排队等待，因此缩卡运行单独输出结果，适合先验证训练轨迹。复现原拓扑下的迭代耗时需要单独的时序验证。

## 用较少的进程复现 SUM 归约

```bash
# 从 8 个真实参与者录制原始输入与结果
torchrun --standalone --nproc-per-node=8 --module crystal_ascend.reduce_proxy capture \
    --device npu --trace-dir runs/sum8 --steps 6 --sizes 1024 65536

# 1 个沙箱和 1 个代理，在一个真实的 2 卡 HCCL 组上执行 SUM
torchrun --standalone --nproc-per-node=2 --module crystal_ascend.reduce_proxy replay \
    --device npu --trace-dir runs/sum8 --output runs/sum8-replay.json
```

对于原有 `L` 个 rank、回放时 `P` 个 rank 的情况，`2 ≤ P < L`。前 `P−1` 个进程生成各自原有的输入，最后一个进程读取其余逻辑 rank 的输入并在主机上求和。然后所有物理进程实际执行 `all_reduce(SUM)`。示例使用取值有界且能由 FP32 精确表示的整数，因而可以在每个参与者上逐字节检查原结果。报告中的通信耗时属于新的物理组，代理聚合、磁盘 I/O 和结果校验位于计时区间之外。

### 在自己的 PyTorch 训练脚本中录制 SUM

`SumTrace` 提供显式的、同步的默认进程组 FP32 SUM。先由训练脚本选择当前设备并初始化 `torch.distributed`。在需要观察的一段训练代码中，将原有 `dist.all_reduce(tensor)` 调用替换为 `session.all_reduce(tensor)`。张量会原地更新。下面的 `train_steps` 是调用方自己的训练循环，接收一个归约函数参数。

```python
from crystal_ascend.sum_trace import SumTrace

# 首次以原始进程数运行，所有 rank 按相同顺序执行归约。
with SumTrace.capture("runs/training-sums") as session:
    train_steps(reduce_sum=session.all_reduce)

# 另一次以较少进程启动，保留的沙箱使用相同样本、种子和逻辑 rank。
with SumTrace.replay("runs/training-sums", rtol=1e-5, atol=1e-6) as session:
    if session.is_proxy:
        session.run_proxy()
    else:
        train_steps(reduce_sum=session.all_reduce)
```

上面两段分别在录制作业与回放作业中执行。脚本如需按原组大小取平均、分配数据或构造模型，回放时仍须使用录制时的逻辑配置。录制至少需要 3 个 rank，回放至少保留 1 个沙箱和 1 个代理。在这个上下文中，默认进程组只应执行经过 `session.all_reduce` 的通信，否则代理无法参与对端的其他调用。接口会核对调用次数、张量形状、沙箱输入和最终归约结果。普通浮点数改变求和顺序后可以产生舍入差异，因此容差可配置。DDP 自动发起的梯度同步及其他集合通信需要另外接入。训练归约记录会保存实际张量内容，默认应写入本地实验目录。

## 两台机器

如果希望有一条流水线跨机器传递激活和梯度，可在两台机器上各启动一个进程。分别将 `NODE_RANK` 设为 `0`、`1`，在两个终端中设置相同的 `MASTER_ADDR`、`MASTER_PORT` 和 `SHARED_RUN`。`MASTER_ADDR` 指向两台机器均可访问的 rank 0 节点，`SHARED_RUN` 指向共享目录。在两台机器上按同一顺序执行。

```bash
launch=(torchrun --nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK"
        --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --module crystal_ascend.workload)
"${launch[@]}" baseline --output-dir "$SHARED_RUN/baseline"
"${launch[@]}" capture --output-dir "$SHARED_RUN/capture" --trace-dir "$SHARED_RUN/trace"
"${launch[@]}" replay --output-dir "$SHARED_RUN/replay" --trace-dir "$SHARED_RUN/trace"
```

在任一节点执行 `python -m crystal_ascend.report "$SHARED_RUN/baseline" "$SHARED_RUN/replay"`。此配置同时需要节点间 PyTorch rendezvous 和 HCCL 网络连通，实际双机结果有待验证。

## 验证范围

已在 CPU/Gloo 上运行 2 进程 FP32、4 进程 BF16 的流水线基线、录制及回放，逐步检查沙箱参数更新。另以 4 个逻辑 rank 录制流水线，用 3 个物理进程回放，逐步验证了两个沙箱的指纹。SUM 的独立示例用 4 个进程录制、2 个进程回放，逐 rank 核对结果。上游的图读取器能加载这些流水线的导出文件。安装 `pytest` 后，可从根目录运行 `python -m pytest -q ascend/tests`，其中包含本地多进程测试。

在 950DT 上分别以 8 卡执行 Transformer 梯度 SUM 和固定路由 MoE 变长 AllToAll 的基线与录制，两种模型都通过了 5 卡及 2 卡回放的逐步数值校验。另实测了 8 卡 BF16 流水线、5 卡共享辅助进程回放，以及 4 卡录制、2 卡回放的 HCCL SUM。流水线执行图能从上游读取器载入。单机上的数值正确性和时序接近程度需要分别判断，特别是小张量的专家路由，代理和校验开销可能超过原通信耗时。原版 Megatron 集成、任意逻辑通信组、大规模时序复现及双机拓扑仍需分别实现或验证。
