# Nova 异步 MegaMoE 单算子逐核流水

分支基底为 Nova 74ce8f70。运行时激活输入留在原 A 卡，F 经原版 Dispatch 读取，经 URMA Combine 将 BF16 输出直接写回。打开 interleaved，关闭 A 卡间输入和输出分片。固定单算子构建将 kMaxMbt 保持为 0，因此 kMergeCapacity 为 1。逻辑 DP 内合并 CP 来源，不跨 DP 归并。脚本同时检查运行时设置、预热回执和样本中的逻辑队列号。

## 场景

T 为每张 A 卡实际输入行数，取 4096 和 32768。使用 4 张 A 和 4 张 F，槽 0，均匀 Top6，隐藏维度 5120，中间维度 2304，384 个路由专家和一个共享专家。沿用历史单算子的 65536 行物理容量，输入为相同种子的合成 FP8 数据。每张 A 只发布一份输入。

| 文件前缀 | 并行配置 | 每个 F 处理本轮发布需要的调用次数 | 单次每 F 路由数，4K / 32K |
|---|---|---:|---:|
| cp1 | DP4 CP1 + EP4 | 4 | 6144 / 49152 |
| cp2 | DP2 CP2 + EP4 | 2 | 12288 / 98304 |
| cp4 | DP1 CP4 + EP4 | 1 | 24576 / 196608 |

依次运行 Send、FFN、Recv。各阶段用 Host Store 汇合，等上游所有参与者完成后再启动下游。在每个阶段前交替加入约 2 和 6 ms 的设备延迟，Event 仅覆盖该阶段。每个模式按 L0、L3、L4 做三轮，每轮预热和六次计时，第二轮反转顺序。每级每轮结束后与 L0 的完整 BF16 输出逐位比较，诊断调用检查 FFN 领取与路由计数。正式计时关闭额外回执。任一提交超过预置延迟时，该轮次中的该次发布不进入耗时均值。

## 文件

L3 适合对照流水，每个 MegaFFN 和 Recv 的 32 个核组都保留 Cube、AIV0 和 AIV1 的记录。L4 附加 Core 00 的指令下发区间，会显著改变原有时序。Send 为纯向量核，两种级别都展示 64 个 AIV 的元数据和屏障阶段。L0 作为耗时对照，没有内部事件。内核时间使用本地系统时钟，1 个 tick 按 1 ns 解释，每份 trace 以该次调用最早的入口为零。

- f0 为全局 rank 4，即第一张 F 的第一条真实 MegaFFN，在槽 0 服务 DP0。每个文件只有一次调用。其他 DP 已完成的调用不拼接到这条时间线上。
- send 和 recv 来自全局 rank 0。三个文件来自同一轮留样。各卡时间原点独立，不能通过并排放置推断卡间重叠。
- 数据包包含各 rank 的时间统计、记录校验、摘要和用于生成上述文件的压缩时间戳。其他 rank 的原始 npz 在服务器 RUN_DIR。可以直接给 fine_trace.py 指定某个 npz 和 --frame f1 等以查看其他调用。
- 偏向性能分析时看 summary.csv 的 level 0。call_ms 是连续处理一份发布的 FFN Event 时间按逻辑 DP 数均摊。单个留样的真实 FFN 跨度见 calls.csv 或 trace 的 Kernel span。两者范围不同。
- cores.csv 按单次 f0 输出每核时间。wait_summary.csv 中的平均占比是该类等待在 32 个 Cube 上的时长总和除以 32 和该次 kernel 跨度。已对每个 Cube 核检查计数累加。此比例不能直接换算为可节省的端到端时间。

## 读图

先展开 Core 00 下的 Cube task / ready waits、AIV0 weight tasks、AIV1 loop。Cube tasks 是整个任务边界，Cube waits only 是等待的独立副本。Wait dispatch 等输入块发布，Wait Linear1 ready 等前一级结果，Wait output ring 等旧输出槽释放。AIV1 的 Pull、Push、Epilogue 与综合轨重复展示，不要相加。

- Combine prepare WRITEs 表示读取反向映射和构造 URMA 写描述符。URMA submit block 记录刷新队列和 doorbell 的下发区间。每个标记是软件时间范围。
- URMA outstanding checkpoint 的起点是带检查点的块提交返回后的读钟，终点是同一 AIV1 原有轮询观察到 CQ 完成并通过屏障后的读钟。一次检查点覆盖至多 16 个 M 块。这个区间允许交错 Pull 和后处理，包含轮询观察延迟，不能直接当作 NIC 搬运、纯等待或整组写回时间。重叠量只统计同核已标注的 Pull 和后处理片段。
- Owner drain 展示 AIV1 的 0 号核在发送完成信号前检查所有核进度的区间。Cube 侧的环形槽等待另列。
- Send 的元数据构造和内部同步没有进一步拆开。L4 中的 MAD、搬运等区间是软件下发和相邻标志操作的跨度，不是 PMU 物理执行时长。

## 复现

在 A5 环境中从本目录执行以下命令。build_fine.sh 在独立构建目录给 JIT 和三个异步内核注入标记，不替换框架中的生产内核。CPU 编译完成后，八卡连续空闲 300 秒且取得八卡锁再运行 run_fine.sh。中继提交时使用 --npu。

```bash
bash build_fine.sh
# 将 FINE_BUILD 设为 FINE_BUILD_OK 所输出的目录
export FINE_BUILD
bash run_fine.sh --rows 4096 32768 --rounds 3 --repeat 6
# 将 RUN_DIR 设为 FINE_DONE 所输出的目录
python3 -B fine_pack.py "$RUN_DIR"
```

将 metrics.zip、level3.npz.xz、level4.npz.xz 取回本机的 data 目录。导出需要 Python 3.12、NumPy、Perfetto Python 包及其 protobuf 依赖。Trace Processor 用 --tp 指定本机 trace_processor_shell 可执行文件。复核历史输入可选用 fine_report.py 的 --previous 参数。

```bash
python3 -B fine_report.py data/metrics.zip --out analysis
python3 -B fine_waits.py data/level3.npz.xz --out analysis
python3 -B fine_urma.py data/level3.npz.xz --out analysis
python3 -B fine_trace.py data/level3.npz.xz --out L3
python3 -B fine_trace.py data/level4.npz.xz --out L4
python3 -B verify_fine.py L3 L4
```
