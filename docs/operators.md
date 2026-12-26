# 单算子与通信

[返回入口](../README.md) · [环境](setup.md) · [结果](results.md)

各行命令在宿主机交接目录执行，沿用已设置的 CONTAINER、TRIAL。均不需要模型权重。

| 实验 | 构建 | 运行 |
|---|---|---|
| 两版本配对精度与延迟 | `bash a5.sh build op` | `bash a5.sh run op` |
| EP4、EP8、基线三种 CP 的 128～64K 扫描 | `bash a5.sh build sweep` | `bash a5.sh run sweep` |
| 基线 L0、L3、L4 逐核流水 | `bash a5.sh build fine` | `bash a5.sh run fine` |
| URMA 一对一、一对三读写与选路 | `bash a5.sh build links` | `bash a5.sh run links` |

## 核心配对实验

`op` 共用 base32 和 four 的 65536 MBT 构建。每卡每槽 T 为 4096 或 32768，合成 FP8 激活、MXFP4 权重、384 个路由专家、均衡 Top6。先在镜像原版 EP4 生成两个槽的参考，再核对异步结果的完整 BF16 输出摘要、输入和权重指纹、领取次数及路由数。接着做 3 轮 × 6 次测量。

| 模式 | 每 F 处理两槽的领取次数 | 4K / 32K 每 F 每次路由 |
|---|---:|---:|
| DP4CP1 | 8 | 6144 / 49152 |
| DP2CP2 | 4 | 12288 / 98304 |
| DP1CP4 | 2 | 24576 / 196608 |

动态归并关闭，CP2、CP4 仅按同一 DP 固定组服务。完整异步接口先做双槽冒烟，再按 Send、FFN、ShardReturn、Recv 独立计时。每段先等上游全部完成，再交替放入 2 和 6 ms 设备延迟。事件区间不含人工延迟。下发超过预留时间则剔除该对样本。每路由卡时等于各段各参与卡时间之和除以 `4 × 2 × T × 6`。扣除回读列只是完全重叠假设。

`work/$TRIAL/results/op/` 包括 raw.zip、comparison.csv、stages.csv、trials.csv。EP4 用于数值校验，EP8 列用 [历史扫描](../reference/op/DG_EP8_BS_256_64K.csv) 的固定值。需要新同步数字时运行 sweep，查看对应 T 的 summary.csv。sweep 使用单独的 65536 行固定领取构建，不能直接替代 four 的双槽配对入口。

## 逐核 trace

fine 使用基线专用的附加打点脚本，来源为 797d3b24，置于 [lab/fine](../lab/fine)。不修改正式 JIT 缓存。L0 用于比较延迟，L3 查看 32 个核组，L4 用于观察 Core 00 更细的下发顺序，扰动显著。单个 f0 文件只含第一张 F 的一次 MegaFFN。不同卡的零点独立。

在 Python 3.12 分析机执行以下命令。已有数据直接用 reference/fine，新数据换成从服务器取回的 results/fine 目录。可选第三个参数为 trace_processor_shell 路径。

```bash
python3 -m pip install -r lab/fine/requirements.txt
bash tools/traces.sh reference/fine reports/traces
```

在 Perfetto 打开 `reports/traces/L3/cp1_T32768_f0.pftrace`。详见[轨道说明](../lab/fine/NOVA_FINE.md)。时间单位和独立计时的定义应分开看，避免把重复轨道相加。

## 带宽

links 按 A0～A3 轮换发起。每次只有一个发起者。分别测 12 个有向卡对和一对三，同时比较 AIV / CCU、READ / WRITE、CCU 层 0 / 层 1。AIV 固定使用层 1。两轮端点指纹匹配数应结合现场拓扑检查。每对端 1～240 MiB，4 轮、4/8 ms 延迟、单次和连续五次调用。有效带宽只计远端数据一次，一对三分子取三份载荷。

```bash
python3 -B tools/replay.py links --data "work/$TRIAL/results" --out "work/$TRIAL/reports"
```

查看 comparison.csv、detail.csv、by_pair.csv、fits.csv。加 `--xlsx` 可生成工作簿，需额外安装 xlsxwriter。CPU 地址布局自检可在解压目录执行 `bash tools/geometry.sh`，需要支持 C++20 的 g++。
