# 准备与排障

[返回主文档](../README.md) · [单算子](operators.md) · [整模型](e2e.md)

## 前提

- 联网端使用 Linux、Git、Python 3.12。A5 服务器使用已有镜像，运行时无需联网。目标为 aarch64、8 张 Ascend 950DT、卡号 0～7。
- 原镜像 `local/vllm-ascend:a5-v035-9191355f-20261216`。镜像 ID 为 `sha256:4477ba5bfe2e0aead362024a9ae2bfa23120fcea3513b5e932e04a8483e6fd90`。vLLM `4cc0dd4c`，vLLM Ascend `9191355f`，CANN 9.3.0.P253，DeepGEMM-Ascend `fd5d22d`。检查清单位于镜像内 `/usr/share/vllm-ascend/build-info.json`。
- 端到端需要 Flash 1017 v1 的 48 份真实权重及 tokenizer。启动器校验 4 个元数据文件摘要和权重分片存在性。Engram 使用 Host UVA，宿主机与容器要有足够可用内存和共享内存。
- 工作目录需可写，路径不含空格和冒号。构建后不要移动目录，JIT 缓存会引用绝对路径。无需全局 pip 安装 AFD 或另装旧版自定义 OPP。

## 容器

按 [README](../README.md) 获取离线包并解压。以下命令均从解压目录执行。已有容器时，确认解压目录和模型在容器中同路径可见，将名称换成实际名称。

```bash
export CONTAINER=your_existing_container
export TRIAL=trial01
export MODEL_PATH=/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1
bash a5.sh check all
bash a5.sh build core
```

需要新容器时，将 CONTAINER 改成一个未占用的名字，改用 `bash a5.sh create all`。该命令沿用实验机的 Ascend runtime、root、特权容器、宿主网络及 IPC 和无限 memlock，映射八卡、驱动、固件、拓扑、hixlep 和相关 IB 库，在受信实验机上使用。模型目录只读。已有容器不会被替换。无模型时用 `create op` 或 `check op`。

已有整个环境且已进入容器时，可执行 `python3 -B run.py build core` 和 `python3 -B run.py run core`。推荐宿主机入口，额外提供跨容器文件锁。每次 run 用 npu-smi 检查 8 张卡连续空闲 300 秒，运行前再次检查。锁只协调使用同一锁的作业，仍需保证独占。

## 构建与恢复

- `build core` 生成 base4、base32、four。单算子配对只需 `build op`。扩展套件可选 `build sweep`、`build fine`、`build links`。全部构建使用 `build all`。
- `work/$TRIAL/` 下保存构建、阶段日志、完成记录和结果。框架阶段重试会复用同一 TRIAL 的成功记录。需要真正重测、变更配置或修改源码时使用新 TRIAL。单算子会重新运行。
- 遇到失败先看启动器打印的日志路径，随后查看 `runs/` 内对应时间戳目录的 `error_A*.txt`、`error_F*.txt`、`A.log`、`F.log`。先处理第一处错误。可选 torchcodec 警告本身不足以判定失败。
- 卡在 Engram 注册时检查 `free -h`、`df -h /dev/shm`、`ulimit -l` 和容器内存限制。HCCL 初始化异常时核对设备映射、root 身份、拓扑和 rootinfo。32K 校准保留 8 GiB 初始 KV，历史 4 GiB 配置曾失败。
