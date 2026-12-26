# VA 0.35 离线端到端

[环境](setup.md) · [流水](design.md) · [历史结果](results.md)

固定单机八卡、真实权重、tokenizer、Host UVA Engram、APC 关闭、输出一个 token。同步指镜像原生 DP8 EP8 的融合算子，调度器也开启异步。异步只跑 A0～3 上的 DP4CP1 和 F4～7 上的 EP4，TP、PP 均为 1，DBO 双槽，交错读取，URMA Combine。两边均开启 chunked prefill、bounded replay 和深度 2 的调度队列。性能阶段强均，精度阶段真实路由。

| 输入长度 | 原生每 DP | 异步每 A | 原生 / 异步 max_num_seqs | 上下文 |
|---|---|---|---|---:|
| 4096 | 1 条，MBT 4096 | 2 条，MBT 8192 | 2 / 4 | 16384 |
| 32768 | 1 条，MBT 32768 | 2 条，MBT 65536 | 2 / 4 | 32896 |

## 常用命令

```bash
bash a5.sh build e2e
bash a5.sh run smoke
bash a5.sh run accuracy
bash a5.sh run e2e
```

- smoke 对两个版本都测归并上限 1、8，检查真实首层权重、空轮询恢复、槽位回执和排空。
- accuracy 先跑原生，再核验两版 16 道题的单 token、交换顺序与相同输入。默认上限 8，可选 `--limit 1`。通过是初步正确性证据。
- e2e 每个长度先跑原生，再对每个异步版本按上限 8 校准，随后依次跑上限 1、8。每组预热、负载探测后测 120 个稳态批，共 960 条请求。两档限额可共用同配置校准。4K 基线构建上限 8192，32K 基线和四算子均 65536，单槽上限为其一半。
- `build core` 与 `build e2e` 构建相同。只跑一部分时用下面的命令，运行前可用 `python3 -B run.py plan e2e` 检查任务顺序。

```bash
bash a5.sh run e2e --case native --size 32k
bash a5.sh run e2e --case base --size 4k --limit 1
bash a5.sh run e2e --case four --size 32k --limit 8
bash a5.sh run calibrate --case both --size both
bash a5.sh run full --case four
bash a5.sh run profile --case four --size 4k --limit 8
bash a5.sh run counters --case base --size 32k --limit 1
```

full 在同一组进程内完成 4K 冒烟、真实路由精度和强均校准。profile 为异步两版提供 3 个实测 forward 的 msprof 入口，查看输出目录 profile_index.csv 和 profile/A、profile/F。counters 开启 FFN 内部统计，单独校准，查看 ffn_pipeline.csv 和 pipeline-F*.json。两类诊断均不混入正式吞吐。同步原版入口支持 native-accuracy 和 native-benchmark。

## 输出与复算

工作目录为 `work/$TRIAL`。框架阶段保存在 `runs/{normal,counters}/长度/版本/模式_时间戳_*/`。completed 下的记录指回成功目录。新实验使用新 TRIAL。重新分析同一批结果无需再用卡。

```bash
python3 -B tools/replay.py e2e --data "work/$TRIAL/results" --out "work/$TRIAL/reports"
```

- throughput.csv 用各 DP 首末完成时刻交集，计左开右闭区间的完成输入 token 数。per_card 除以 8，including_drain_tps 另计收尾。forward 和 gap 列为逐 DP 真实调用 p50 的中位数。
- width.csv 同时汇总全部层、前 20 层全长、后 20 层每请求 128 行。对每张 F 按 claim_sizes 切分有效 receipts。width 为票数除以领取次数。distinct_dp 按每次领取的逻辑槽号整除 2 后去重，再对所有领取求平均。cross_fraction 是实际跨 DP 的领取比例。
- 每张 F 每个阶段应有 19,200 张票，四卡稳态合计 153,600 张。每张 F 总路由应为 `120 × 2 × 20 × (T+128) × 6`。四算子检查 A.log 中 RETURN_ARMED，确认回读服务实际启动。
