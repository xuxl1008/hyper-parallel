# DeepSeek V4.1 Indexer 的 CP8 均衡与前向掩盖实验

本目录包含主机规划检查、单机 Gloo 精度对照和 950 单机八卡基准。使用合成序列和随机初始化权重，无需下载模型。
框架接口与限制见[使用指南](../../../docs/guide/deepseek_v41_indexer_cp.md)。

## 准备

在仓库根目录执行。使用已配置 HyperParallel PyTorch 后端的环境，安装当前检出的代码。
CPU 检查使用 Python 3.11、PyTorch 2.13、Transformers 5.23 的 DeepSeek V4 配置及仓库内的 RMSNorm 参考实现。
若环境依赖 CANN，请先加载对应版本的环境脚本。950 另需匹配的 torch_npu、HCCL 和 CANN 稀疏注意力算子。

```bash
python -m pip install -e . --no-deps
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HUB_OFFLINE=1
export HP_CP_RESULTS="$PWD/../v41_cp_results"
ex=examples/torch/deepseek_v41_indexer_cp
python -c 'import hyper_parallel as hp; print(hp.__file__)'
```

## 先检查 CPU 路由和精度

```bash
python "$ex/smoke.py"
python "$ex/gloo.py"
GLOO_CP_SIZE=8 python "$ex/gloo.py"
GLOO_CP_SIZE=8 SPLIT_ID=1 python "$ex/gloo.py"
```

- [smoke.py](smoke.py) 按 3 种算法、2 种通信、每卡 8K / 16K、10 种文档布局、11 个配置检查 1,320 份计划。
  每份检查 8 个 rank 的判定与 split。另有 48 组门槛边界。`cp8_routes.csv` 给出排除本卡复制后的远程 Q 行数及前缀 K 行数。
  `boundary.csv` 中 R 等于峰值减少的有效 QK 对数除以每卡 Q 行数和 1280。这里没有设备计时。
- [gloo.py](gloo.py) 在 Linux 本机回环上使用小尺寸 FP32 Full → Reindex → Reuse。
  每次跑 64 组，覆盖 r1 / r2、Index K 和 Main KV 分别选择 AllGather 或前缀 A2Av、奇数文档和均衡回退。
  普通前向和非重入重算都对照连续分片，逐项检查 TopK、输出、输入和参数梯度。`SPLIT_ID=1` 只改变 ID 返程组。
  不要使用 `python -O` 跳过断言。同一组 CPU 命令会覆盖对应 CSV 或 JSON。

## 950 上先跑一轮

使用独占的 8 张卡，物理卡号和本机 rank 均为 0 至 7。保持 Torch 确定性关闭和 NPU 确定性级别 0。
[run.sh](run.sh) 先用 [audit.py](audit.py) 检查 `npu-smi info`，确认健康空闲后才启动。
每个场景前后核对卡号和 8 个进程的 PID。输出格式、容器 PID 映射或可见设备不匹配时会退出。
离散检查无法排除短暂干扰。脚本不调整驱动、设备共享或其他作业。

```bash
bash "$ex/run.sh" --name first --cases 8192:long,8192:mix --warm 1 --reps 2
python "$ex/results.py" first
```

这轮仅检查链路。每次正式运行用新名称，默认 5 轮预热、21 轮计时，轮内用相同的随机顺序交错比较各方案。
所有 rank 复用预先构建的 CPU 计划。固定 B=1、CP8、TP1、r2、隐藏维 5120、qr 维 1280、Indexer 32 × 128、TopK 512。
计时范围是一个 BF16 Full 注意力层的前反向，含压缩、选点、稀疏注意力和 KL。保留原反向调度。
不含数据加载、CPU 规划、优化器更新或其他层。为兼容 CANN 的参数类型，各组对 sinks 传相同存储的可微视图。

```bash
bash "$ex/run.sh" --name greedy
bash "$ex/run.sh" --name prefix --prefix
bash "$ex/run.sh" --name zigzag --alg zigzag
bash "$ex/run.sh" --name hybrid --alg hybrid
bash "$ex/run.sh" --name band --boundary
bash "$ex/run.sh" --name sid --split-id
python "$ex/results.py" greedy
```

默认测每卡 8K 和 16K 的单长文 `long`、长短混排 `mix`，以及每卡 8K 的按卡对齐 `local`、每两卡一篇 `pair`、长文在尾 `tail`。
每卡 8K 和 16K 分别对应全局 64K 和 128K。`--cases` 还可选 `front`、`short`、`hold0` 至 `hold8`。
`--prefix` 同时切换两路 bank。greedy / hybrid 的块长为 2048，hybrid 的长文门槛为 16384。

| 对照 | 所隔离的改动 |
|---|---|
| `none → force → gate` | 连续 owner、强制均衡、按压缩率判定。检查短文上是否正确回退 |
| `gate → place → refine` | 同一算法下增加整组重排，再允许等长交换。zigzag 不做交换 |
| `place → early` | 在同一份路由下，先发 worker 输入再做本地 KV 压缩。保持 Index K、Main KV、TopK ID 的相对顺序 |
| `--boundary` | 8 个临界布局。`gate5 / gate55 / gate` 的每行削峰要求为 6400 / 7040 / 7680 对。`gate5_place` 在 6400 上增加重排 |
| `--split-id` | 比较 `force / place / early` 与相应的 `_sid`。只为 ID 回传建独立组，观察可能的排队影响 |

门槛是实验参数。一次 worker Index Q GEMM 名义算量折合每行 1280 个 QK 点积。
投影有机会与 Index K 通信并行，层末也可能由 Main KV 决定。只对实际削峰量设置一次总要求，不额外扣除完整投影成本。
应在相同调度下结合多个文档布局比较，避免用单机上的单个样本设置默认值。

## 可选的 worker Partial RoPE

仅当已有目标设备适配的 ops-transformer 自编包时启用。加载该包的环境脚本，让动态库和算子注册目录对应同一次构建。
`HP_ROPE_PYTHON` 指向包含 `cann_ops_transformer` 的 Python 源目录，`HP_ROPE_OPAPI` 指向包含
`aclnnInplacePartialRotaryMul` 的共享库。脚本核对导入路径和符号。请另行确认运行时实际加载的算子版本。

```bash
export PYTHONPATH="$HP_ROPE_PYTHON:$PYTHONPATH"
bash "$ex/run.sh" --name rope --modes none,force,place,early,partial,both
python "$ex/results.py" rope
```

`partial` 只对无梯度的 worker Q 进行融合旋转，`both` 同时提前分发。保持 owner 投影和 Index K 的可微路径。
输入副本与旋转表展开计入时间和显存。先检查汇总中的 `worker / early / partial`，确认预期路径实际执行。

## 诊断投影还有多少时间暴露

```bash
cases=8192:long,8192:mix,16384:long,16384:mix
bash "$ex/run.sh" --name lateprobe --diagnose --cases "$cases"
bash "$ex/run.sh" --name earlyprobe --diagnose --early --cases "$cases"
python "$ex/results.py" lateprobe
python "$ex/results.py" earlyprobe
```

诊断仅运行训练模式前向，保持输入、权重、任务、通信和 owner 投影不变。
优先使用 `place`，判定回退时改用 `force`。`actual` 为同次运行基线。
`skip_gemm / skip_rope / skip_both` 分别复用 worker 的投影输出、旋转输出或两者。
`copy_gemm / copy_rope` 加一次本地复制，辅助区分计算与读写。缓存仅在本次固定输入试验中有效。
测得的是改变执行路径后的时延差，还会受到缓存、内存带宽和排队影响。不要把两个单项直接相加，也不要用诊断模式估算训练显存。

## 如何读数

[results.py](results.py) 读取 `$HP_CP_RESULTS/<名称>_r0.json` 至 `_r7.json`，生成 `<名称>_summary.csv`。
每个名称都要单独汇总。先检查完整性、执行路径和误差，再使用时延。

- `topk_slots` 统计对照参考的不同 ID 槽数。整层以 `none` 为数值参考，`out_rel / max_grad_rel` 是各卡输出及所查梯度的最大相对 L2 误差。
  检查输入梯度、Indexer Q/K/合并权重、主 KV 投影和 sinks。若有差异，需单独分析。计时完成不代表精度合格。
- 每轮先取各卡最大时间。`base_ms / test_ms` 是两组中位数。`paired_ms` 是逐轮基线减变体的中位数，正值代表变快。
  `low_ms / high_ms` 是 3000 次配对重采样的 95% 区间。`wins` 为变快轮数。区间跨零时请保留不确定性。
- `fwd_ms / bwd_ms` 分别取各阶段最慢卡，二者相加可能不同于总时间。`wall_ms` 包括 host 侧发起和等待。
  `peak_mib` 是从本步起点到峰值的最大增量分配量，`delta_peak_mib` 为相对该行基线的差值。进程总显存另计。
