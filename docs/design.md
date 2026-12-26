# 代码与框架流水

[版本与命令](../README.md) · [结果](results.md)

源文件路径以 AFD 仓库为根。两条分支都含 V4.1 专用 connector 和模型适配。不要把两个版本的 Python、扩展、缓存目录交叉替换。下面的路径在 `sources/base` 和 `sources/four` 均可查阅，四算子特有项除外。

| 位置 | 作用 |
|---|---|
| `afd_va035_offline.sh`、`recipe/npu/va035/{launch,worker,roles}.py` | 配置检查、八卡进程、权重、校准、稳态和退出 |
| `afd_plugin/model_executor/models/npu/deepseek_v41/ubatch.py` | 两个微批各自维护元数据和工作区，空 replay 逐层交还控制 |
| `afd_plugin/connectors/npu/async_mega/dsv41.py` | 建通信组、Send / yield / Recv、F 连续预下发、排空 |
| `afd_plugin/v1/worker/npu/flash_metrics.py` | 负载、有效领取、路由、吞吐和显存统计 |
| `csrc/npu/deep_gemm/afd_deep_gemm/mega/` | Python 接口、两槽代际与资源生命周期 |
| `csrc/npu/deep_gemm/afd_deep_gemm/include/deep_gemm/` | 三个异步内核、comm、layout、URMA 队列 |
| `csrc/npu/deep_gemm/aicpu/` | four 的 AICPU 门控、CCU 读取和完成发布 |

## 流水

1. A 侧完成 Attention 和路由，按微批槽位 Send，随后 `dbo_yield()`。另一微批可以先发 Send，再回到前一微批 Recv。两个槽同层都可能在途。前一代未收完时不能覆盖该槽。
2. F 在单流上最多预下发 8 个调用，设备领取已就绪的同层票据。预下发深度与单次领取的归并上限是两个独立参数。上限 8 不要求攒满 8，也不保证有 8 个不同 DP。
3. 基线激活留在 A 源卡，F 交错读取，用 URMA 将 BF16 结果直接写回。共享专家保留在 A。
4. four 保留共享专家的本卡输入。Send 将 FP8 激活和缩放按 token 分为四段，其中三段发往其他 A 卡。F 依据原始来源、槽位和 token 定位物理分片，按分片目的地回写 Combine 结果。
5. 原始 A 卡的 ShardReturn 在独立流上等待四张 F 的完成信号。AICPU 检查就绪，CCU READ 拉取远端三段，每对端按最多 240 MiB 分块，随后 AICPU 发布可用标记。Recv 按原 TopK 顺序规约并加共享专家。双槽各有流和暂存区。退出前排空。

## 定位版本

- [连续预下发](https://github.com/lqy16/afd-plugin/commit/cf64dff678be0f5ad9551c6a0fb63904600539ff)、[同层归并](https://github.com/lqy16/afd-plugin/commit/803b4b3c)、[交错读取](https://github.com/lqy16/afd-plugin/commit/afcfc0e7)、[URMA Combine](https://github.com/lqy16/afd-plugin/commit/d847cf99) 均已包含在基线。
- [两版本完整差异](https://github.com/lqy16/afd-plugin/compare/74ce8f7029a3809d383fbec0fd37815f923b0598...0a26449053d2f0b7483e1cc28bf0b0a873ef0cc2) 包括输入分片、回传分片、框架接入、32K 上下文和测试。单算子历史数据从配对实验中选出未归并样本，交接版已固定该行为。
- 做开发时直接在个人 fork 的分支上创建新分支。交接仓库中的 sources 为固定快照，手改会触发校验。更新实验版本时另存提交、导出清单和参考结果，保留原版对照。
