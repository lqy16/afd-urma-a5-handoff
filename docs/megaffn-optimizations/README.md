# A5 异步 MegaFFN 实现与实测对照

**同样计算 49,152 条路由，每张 F 从一个来源取数用时 6.557 ms，从四个来源取数用时 4.152 ms。** 本目录汇总 2026 年 12 月 27–28 日的后续实验。已经使用 URMA 回写的部署，可从[错峰取票](urma.md)开始。只有一张 A 就绪时，重点看[混合回写](experiments.md#mix8)和[双路 MTE](mte.md)。

本目录仅提供原理、11 份独立补丁和 23 张实测汇总表。没有将这些补丁应用到算子，也没有改变本仓库的基线构建、实验脚本或原始测量档案。原始数据仍由 [tools/replay.py](../../tools/replay.py) 复算，后续实验的取数方式和单位见[表格索引](data/README.md)。

| 评审入口 | 对应实现 | 32K 对照 | 适用条件 |
|---|---|---|---|
| [双路 MTE 与 A.Send 分桶](mte.md) | [主补丁](mte/dual_mte_bucket.patch) · [可选启动器](mte/va035_env.patch) | 一张 A 的一张票，最慢 F 13.656 → 6.790 ms，单层闭环 15.895 → 7.843 ms | 原路径为 MTE，回传仍是完整 BF16 |
| [错峰取票与同槽优先](urma.md) | [调度补丁](urma/cp1-same-slot.patch) | 四张 A 各两槽，八张票整轮 56.612 → 49.461 ms | 多张 A 有票，单次只取一票，在 URMA 回写下验证 |
| [混合回写](experiments.md#mix8) | [分出约 1/8 的行](urma/cp1-mix8.patch) | 只有 A0 发两槽，F 单次均值 6.559 → 6.349 ms | 单独实验，4K 回退 |
| [四算子分片回读](experiments.md#ccu) | [CCU 选路](four/ccu-layer1.patch) | 四张 A 各两槽，八张票整轮 52.206 → 44.176 ms | 已有 ShardReturn 的分支 |
| [可逆回传](experiments.md#codec) | [动态 12 位](codec/dynamic-only-tight12front.patch) · [动态 11 位](codec/dynamic-only-pad64front.patch) | 一张活动票，12 位单层闭环 6.463 ms，11 位最慢 F 104.92 ns/route | 两端同时换协议，研究用 |

表内各行属于不同实验。不同计时窗口不能排序，改进百分比不能相加。尤其 **MTE 的约 50% 降幅以单路 MTE 为基线**。现有 URMA 回传本身已经很快，本次没有同批证明双路 MTE 比它快。

## 先对齐工作量

A 是 Attention 卡，F 是 FFN 卡。一个槽是 A 持有的一套输入、路由和返回缓冲。一张票表示某个 A 的某个槽有一代输入可执行。四张 F 分别计算自己负责的专家，同一张票需要四张 F 分别处理，A 才能收齐。

```text
A.Send   发布本槽输入和路由描述，写 posted
                       ↓
F        领取票 → 按路由读 FP8 和 scale → GMM1 → SwiGLU → GMM2
                       ↓                             ↓
A.Recv   按原 TopK 次序归约并加共享专家 ← 等待本票完成 ← 回写专家结果
```

A5 单机八卡，A0–A3、F0–F3，H=5,120，中间维 2,304，384 个路由专家，Top6，主性能用例使用均衡路由。32K 指 32,768 个 token。单票共 196,608 条路由，每 F 负责 96 个专家，每专家 512 行。

| 逻辑输入分布 | 每次每 F 路由数 | 每次每 F 平均耗时，MTE 读、URMA 写 |
|---|---:|---:|
| 1 张 A × 32,768 | 49,152 | 6.557 ms |
| 2 张 A × 16,384 | 49,152 | 4.179 ms |
| 4 张 A × 8,192 | 49,152 | 4.152 ms |

这一组固定总输入，把同一份数据切到不同来源，Send 在计时前完成，关闭跨 DP 归并。单源比四源慢约 2.41 ms。逐核计时里，计算核等待输入块多约 1.49 ms，计算下发完后等待其他核收尾多约 0.94 ms。后者包含通信和后处理，不能全部算成网络传输。以上数据来自连续设备事件和配套打点。多 A 双槽调度实验则是**每张 A 每个槽各有 32K**，八张票的工作量是单票的八倍。

同步原生 DeepGEMM MegaMoE EP8 每卡 32K 输入时，每张计算卡平均处理 196,608 条路由。异步一张票每 F 做的是这个数的四分之一。因此比较计算卡效率时，分别用各自计算卡的实际路由数归一。同步包含共享专家，异步共享专家在 A 端，单看 F 仍不能代替单层闭环。

## 为什么同步能用上更多链路

以这次原生 EP8 的一个均衡专家为例，4,096 行按来源分成八段，每段 512 行。内核按 `((m × 513) % 4096) // 512` 选来源。前八个 m 映射为 0、1、2、3、4、5、6、7。第一个 256 行通信块中，32 个通信核已有机会访问本地和七个远端。432 个采样块都观察到七个远端，稳定段 1 μs 窗口内发出读写指令的远端数中位数也是 7。这个统计不等于每个时钟周期都有七条物理链路在传数据。

一个计算 wave 可以包含多个 M 块上的矩阵任务，读入又能提前于当前计算，二者没有逐 wave 对齐。异步单票的关键限制是所有行都属于同一个 A，再怎样重排行号也变不出第二个来源。下文的错峰、双路、分片和压缩分别改变了取票顺序、同一对卡的路径数、数据所在位置和需要搬运的字节数。

## 为什么两条优化路线都成立

- **有多个就绪来源**时，可以让 F 优先访问不同 A。每个 F 仍然只取一张票。错峰让四张 A 的链路更有机会同时工作，同槽优先还可以减少 A 按序接收的等待。
- **只有一个就绪来源**时，每张 F 最终都得访问同一 A。双路 MTE 让同一对 F、A 并行使用两条路径。混合回写只把部分 URMA 写分给 MTE。可逆编码则直接减少结果字节。
- **已经有分片服务**时，数据持有者可以扩展到其他 A，需要同时算上输入分发和结果回收。CCU 实验优化的是后一次搬运。

## 代码基线与复核

补丁路径相对 [lqy16/afd-plugin](https://github.com/lqy16/afd-plugin) 的源码根目录。以下两组提交与本仓库的 [sources.lock.json](../../sources.lock.json) 一致，均基于异步 DeepGEMM 实现。

| 包内目录 | 源码分支 | 固定提交 |
|---|---|---|
| `mte/`、`urma/`、`codec/` | `feat/va035-dsv41-dg-megamoe-nova` | `74ce8f7029a3809d383fbec0fd37815f923b0598` |
| `four/` | `feat/va035-nova-urma-shard-return` | `0a26449053d2f0b7483e1cc28bf0b0a873ef0cc2` |

### 在本地检查补丁

从交接仓根目录运行下面的只读检查。先将 `BASE` 和 `FOUR` 指向两个独立、干净且已检出对应版本的算子源码目录。`--check` 不写入源码。保持交接仓的 `sources/base` 和 `sources/four` 原样，`run.py` 运行前会检查它们与锁文件是否一致。

```bash
set -eu
PACK="$(pwd)/docs/megaffn-optimizations"
BASE=/path/to/afd-plugin-base
FOUR=/path/to/afd-plugin-four
(cd "$PACK" && sha256sum -c SHA256SUMS)
test "$(git -C "$BASE" rev-parse HEAD)" = 74ce8f7029a3809d383fbec0fd37815f923b0598
test "$(git -C "$FOUR" rev-parse HEAD)" = 0a26449053d2f0b7483e1cc28bf0b0a873ef0cc2
for patch in "$PACK"/mte/*.patch "$PACK"/urma/*.patch "$PACK"/codec/*.patch
do
    git -C "$BASE" apply --check --whitespace=error-all "$patch"
done
for patch in "$PACK"/four/*.patch
do
    git -C "$FOUR" apply --check --whitespace=error-all "$patch"
done
```

每个实验从干净基线开始。唯一配套的组合是 `mte/dual_mte_bucket.patch` 加可选的 `mte/va035_env.patch`。同槽优先已含轮换，双分片已含层 1 选路，三个可逆回传补丁分别包含各自的双路和 Send 实现。切换实验时重建相应的主机扩展、设备代码、JIT 缓存和通信组，四算子版还需重建回读服务。

本目录不含模型权重、机器配置或实验调度环境。[SHA256SUMS](SHA256SUMS) 只校验新增材料。CSV 是历史实测汇总，包含反序复测和负收益，不能用来重建每次设备事件。新增实验尚未测整模型吞吐或真实请求时延。
