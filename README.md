# A5 · VA 0.35 · 异步 URMA MegaMoE 实验交接

本仓库用于在同一台 Ascend A5 上复现 DeepSeek V4.1 Flash 1017 的双微批离线 prefill 实验。核心对照是**异步 URMA 基线**与**异步 URMA 基线加 Dispatch / Combine 双向分片和 ShardReturn**。整模型另测镜像原生 DP8 EP8 作为同步参考。两套异步实现都保留了提前 Send、连续预下发 FFN、按就绪票据动态归并的框架流水。

| 要做的事 | 入口 |
|---|---|
| 在普通 Linux 电脑复算历史结果 | 下方第一步，只需 Python 3.12 标准库 |
| 从零准备代码、容器、编译和排障 | [环境与离线部署](docs/setup.md) |
| 找到两个分支、流水、代码入口和待验证假设 | [实现与接手指南](docs/design.md) |
| 跑单算子、EP4/EP8 扫描、带宽、逐核 trace | [单算子与通信](docs/operators.md) |
| 跑真实权重冒烟、精度、显存校准、稳态吞吐与 profiling | [端到端测试](docs/e2e.md) |
| 查原始口径、结果与后续实验建议 | [结果和下一步](docs/results.md) |
| 查看后续 MegaFFN 优化原理、独立补丁及分组实测 | [A5 MegaFFN 优化对照](docs/megaffn-optimizations/README.md) |

## 版本

| 本仓库代号 | 个人 fork 中的分支 | 固定提交 |
|---|---|---|
| `base` 异步 URMA 基线 | [feat/va035-dsv41-dg-megamoe-nova](https://github.com/lqy16/afd-plugin/tree/feat/va035-dsv41-dg-megamoe-nova) | [74ce8f70](https://github.com/lqy16/afd-plugin/commit/74ce8f7029a3809d383fbec0fd37815f923b0598) |
| `four` 双向分片四算子 | [feat/va035-nova-urma-shard-return](https://github.com/lqy16/afd-plugin/tree/feat/va035-nova-urma-shard-return) | [0a264490](https://github.com/lqy16/afd-plugin/commit/0a26449053d2f0b7483e1cc28bf0b0a873ef0cc2) |

两个提交都包含框架代码和算子源码。[sources.lock.json](sources.lock.json) 锁定完整提交、Git 树和导出内容的 SHA256。32K 基线的运行副本会将 `MAX_MODEL_LEN` 从 16384 改为 32896，复现当时的单行修改。四算子分支已有动态上下文长度支持。

**原始实验范围**　`reference/` 中的四算子历史结果使用 CCU 拓扑层 0。原始单算子对照全部关闭动态归并，只有 DP4CP1 的框架实验比较归并上限 1、8。[后续独立对照](docs/megaffn-optimizations/experiments.md#ccu) 补测了层 1 的四算子单层双槽耗时，未更新原始端到端数据。所有新增补丁仅供查阅，现有脚本不会自动应用。

## 第一步 · 无卡复算

```bash
git clone https://github.com/lqy16/afd-urma-a5-handoff.git
cd afd-urma-a5-handoff
python3 -B tools/replay.py
python3 -B run.py plan core
```

看到四项 `REPLAY_OK` 后查看 `reports/op/comparison.csv`、`reports/e2e/throughput.csv`、`reports/e2e/width.csv`、`reports/links/comparison.csv` 和 `reports/fine/summary.csv`。这一步不连接 NPU。也可以只复算一个主题，例如 `python3 -B tools/replay.py e2e`。性能档案是原实验数据，默认工作目录下的 `reports/` 是本次复算输出。

## 第二步 · 联网机准备

可直接在 [Releases](https://github.com/lqy16/afd-urma-a5-handoff/releases) 下载已含两个固定版本精简源码的离线归档和校验文件。GitHub 自动生成的 Source code 包仍需联网获取算子。若要自行打包，在上面的仓库目录执行以下命令。

```bash
python3 -B prepare.py pack
(cd dist && sha256sum -c afd-urma-a5-handoff.tar.gz.sha256)
```

把 `dist/` 下的两个文件传到 NPU 宿主机一个新的可写目录。服务器不需要访问 GitHub。离线包不包含实验镜像、驱动、权重或中继。

## 第三步 · A5 宿主机

默认使用已有镜像 `local/vllm-ascend:a5-v035-9191355f-20261216`。已有同镜像容器且工作目录同路径可见时，用 `bash a5.sh check all` 代替创建。容器挂载和运行权限请先看[环境说明](docs/setup.md)。

```bash
sha256sum -c afd-urma-a5-handoff.tar.gz.sha256
tar -xzf afd-urma-a5-handoff.tar.gz
cd afd-urma-a5-handoff
export CONTAINER=afd-urma-a5-handoff
export MODEL_PATH=/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1
export TRIAL=trial01
bash a5.sh create all
bash a5.sh build core
bash a5.sh run core
```

`core` 会跑双版本单算子、原生同步端到端、两个异步版本的校准和稳态吞吐。默认 4K 和 32K、每组 120 批，不采 profiler。真实权重的冒烟和精度是独立入口，首次接手建议在正式压测前加跑 `bash a5.sh run smoke` 和 `bash a5.sh run accuracy`。构建不占用推理卡。每次硬件运行先等 8 卡连续空闲 300 秒，再串行执行所选阶段。

如果**只有镜像没有权重**，创建时选 `op`，运行 `bash a5.sh build op` 和 `bash a5.sh run op`。其余无权重实验见[单算子文档](docs/operators.md)。新数据在 `work/$TRIAL/`，与历史 `reference/` 分开。重复测量使用新的 TRIAL。

## 历史端到端结果

单卡稳态输入 token/s，八卡总吞吐除以 8。每条请求未命中，强均、Engram、bounded replay、异步调度均开启。

| 每条请求 | 同步 EP8 | 基线 1 | 基线 8 | 双向分片 1 | 双向分片 8 |
|---|---:|---:|---:|---:|---:|
| 4K | 26,421 | 12,549 | 16,822 | 12,955 | 15,176 |
| 32K | 29,027 | 23,070 | 23,888 | 24,474 | 24,597 |

4K 同步仅保留原始汇总。其余九组包含逐 DP 完成记录。历史结果来自不同时段，不能据此保证新任务复现到固定百分比。先检查版本、负载、校准签名、正确性和路由守恒，再看带宽和吞吐。

## 授权与来源

脚本按 [Apache-2.0](LICENSE) 发布。部分部署、分析与数据整理逻辑沿用 [前一版 A5 复现工具](https://github.com/lqy16/afd-dg-a5-repro)。算子、Deep JIT 与第三方文件沿用各自版权头和许可证。仓库内的 `nova` 是原始实验字段，指本文的异步 URMA 基线。
