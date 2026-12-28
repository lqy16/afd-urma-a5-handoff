# 结果表与字段

以下 CSV 从固定版本历史测量汇总按用例、字段筛选。保留原始数值精度，省略机器名、绝对路径和作业标识。正文按展示位数四舍五入。可先核对 `mte-single.csv`、`urma-round.csv`、`urma-mix-one.csv`。百分比字段中 `delta_pct`、`change_pct` 为正表示耗时增加。

## 三算子与四算子

| 表 | 读法 |
|---|---|
| [urma-sources](urma-sources.csv) | 总 token 相同，cp1、cp2、cp4 分别从一、二、四个来源读。L0 为未打点设备事件，后两列是打点的每核平均等待 μs。 |
| [urma-baseline](urma-baseline.csv) | 四 A 均预发，单次一来源，交错顺序。只切换现有回写实现，按 F 单次平均耗时比较。 |
| [urma-round](urma-round.csv) | 每轮四 A 各两槽，每槽 rows 个 token。base32 为原扫描，roll32 每次轮换，slot32 加同槽优先。control 取 baseline 列所标版本。primary 和 reverse 为独立的正反序。 |
| [round-stages](round-stages.csv) | primary、reverse 取票实验和 twoenter、twoexit 分片实验。pre、release_to_last_F、last_F_to_end 相加得到整轮。four1、two1 分别为层 1 的四分片、两分片。 |
| [urma-mix-one](urma-mix-one.csv) | 仅 A0 发双槽。pushk1 为原逐块提交，mix8 为约 1/8 的行改用 MTE。ffn_ms 是四 F 均值，slowest_ms 是四 F 最大值。 |
| [urma-mix-four](urma-mix-four.csv) | 四张 A 预发布，单次只取一张。mix4、mix8 是分流比例的分母，k2、k4 是合并若干 M 块后提交。 |
| [ccu-round](ccu-round.csv) | 原四分片 four 对层 1 四分片 four1。T 为每 A 每槽 token 数，整轮含预下发与排空。 |
| [ccu-read](ccu-read.csv) | 独立 CCU READ 连续块，每对端 240 MiB，peers 表示对端数量。 |

`cp1-first.patch` 仅改变第一次探测，用于诊断。`cp1-rotate.patch` 对应 roll32。`cp1-same-slot.patch` 对应 slot32，已经包含轮换。三者择一。混合回传和分片分别用其他补丁。

## 双路 MTE

| 表 | 读法 |
|---|---|
| [mte-single](mte-single.csv) | 保留完整 BF16 的开关对照，mode 0 为原 MTE，1 为双路与分桶。ready_ms 是四张 F 的最慢设备事件中位数，ready_ns 是每 F 每路由 ns。wall_ms 为另测现场单层闭环中位数。Recv 含等待。 |
| [mte-no-bucket](mte-no-bucket.csv) | 独立早期双路实验，开启后 Send 仍用原算法。 |
| [mte-stream](mte-stream.csv) | 连续 20 轮。a4s2 表示四 A 各两槽，limit 为合票上限。cycle_ms 是每轮平均时长，routes_per_F 为所有轮次合计。 |
| [mte-bw](mte-bw.csv) · [mte-ports](mte-ports.csv) | 分别为独立搬运带宽和端口流量占比。r16w16 为双路分核。mesh 为整组汇总占比，tx、rx 分类列也为比例。 |
| [mte-cores](mte-cores.csv) · [mte-local](mte-local.csv) | 每路由 ns，epprobe 为同步 EP8，fstamp 为异步单路，dstamp 为异步双路。RR、LR、RL、LL 的两个字符依次对应读、写，R 表示远端，L 表示本地。 |
| [mte-send](mte-send.csv) | 依次看位置分核 scatter、并行前缀 prefix、复用序号 reuse、连续桶写 bucket。a1s1 表示一张 A 一槽。 |
| [mte-threshold](mte-threshold.csv) · [最终门限](mte-threshold-final.csv) | 早期 4,096 行与最终 5,120 行启用的两次扫描，bucket_on 只标识 Send 分支。 |
| [小票与容量扫描](mte-small.csv) · [边界输出](mte-edge.csv) | 另一组升、降序容量测试和成对的极端输入。edge 中 off 是对照，on 是候选，同组 signature 应相同。 |

## 可逆回传

[动态单票](codec-dynamic.csv) 中 tight12、pad64 分别是 12 位和 11 位版本。seven 加入合批解码和七项归约，front 进一步把常见前段和原文尾段分区。每个版本均按两种顺序测量。[静态单票](codec-static.csv) 中 reduce11-seven 为静态完整候选。[原生 EP8](native-ep8.csv) 是静态实验同机对照，不能用其整次耗时直接与单张异步票比较。
