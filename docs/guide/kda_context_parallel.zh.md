# KDA 上下文并行使用指南

[English](kda_context_parallel.md) | **简体中文**

Kimi Delta Attention（KDA）通过递推状态连接相邻序列片段。本指南介绍 KDA 的 P2P、AllGather（AG）、
Ulysses 及其混合方式，适用于 Kimi K3 的 KDA 层和库内 `KimiDeltaAttention` 模块。

KDA 的 AG 收集的是状态摘要与转移矩阵，不是整段 K/V。模型调用前仍需将输入按序列连续切分到各个
CP rank，并保持 CP mesh 中的 rank 顺序与全局 token 顺序一致。
混合拆分和 AG 还要求该逻辑顺序与通信组的实际 rank 顺序一致；支持非连续的升序 rank 组。

## 并行方式

设 CP 总大小为 `P`，Ulysses 大小为 `U`，状态 CP 大小为 `R = P / U`，组内 AG 大小为 `g`。

| 方式 | 执行过程 | 适用考虑 |
|------|----------|----------|
| P2P | 各 rank 生成本地摘要，沿序列顺序传递边界状态；反向沿相反方向传递边界梯度。 | 通信工作区较小，依赖链随状态 CP 大小增长。 |
| AG | 各 rank 收集状态摘要和转移矩阵，通过融合算子合并所需的前缀或反向后缀。 | 消除逐 rank 的通信依赖，临时收集缓冲区随状态 CP 大小增长。 |
| RD | 按距离 1、2、4 等有序合成摘要；Triton 反向复用前向转移，Ascend C 反向扫描原生 G/N。 | 长连续文档有对数依赖阶段；TND 按真实 reset 删除无消费者的通信、生产和缓存。 |
| Ulysses | AllToAll 将序列分片转换为 head 分片，计算后恢复原序列分片。 | 减少每个 rank 的 head 数，要求 head 数能被 U 整除。 |
| Ulysses + P2P / AG | 先在 Ulysses 组内交换序列和 head，再在状态 CP 组内执行 P2P 或 AG。 | 用 head 分工减少状态通信量，并减小状态 CP 的规模。 |
| AG + P2P | 连续 g 个状态 rank 组内 AG，由各组最后一个 rank 组成 P2P 链，再向组内广播输入边界。 | 将 AG 临时缓冲区限制到组宽 g，保留组间的串行通信依赖。 |
| Ulysses + AG + P2P | 先做 Ulysses，再在 R 个状态 rank 上执行组内 AG 和组间 P2P。 | 同时调整 head 分工、收集缓冲区和组间链长。 |

组内 AG + 组间 P2P 的前向先收集 S/M；组 owner 接收上一组边界后，按顺序应用组内摘要并发送到下一组。
组内各 rank 根据广播的组入口状态恢复自己的输入状态。Triton 反向收集 G/M，Ascend C 反向收集原生 G/N，按相反的组和 rank 顺序执行。
组间链有 `R/g` 个 owner，但 owner 仍需顺序应用组内摘要，不能将通信跳数的减少直接等同为计算量的减少。

## 配置入口

在训练配置的 `plan_overrides` 中选择完整 KDA 模块族，参见 [模块族说明](linear_attention_module_families.md)：

```yaml
plan_overrides:
  - match: "*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.KimiDeltaAttention
        backend: triton
        conv_backend: eager
        state_cp_method: grouped_allgather_p2p
        ulysses_degree: 2
        allgather_group_size: 2
```

`replace.kind: module` 替换完整模块，`match` 使用实际 KDA 模块路径，不加 `.forward`。
例如 `"*.self_attn"` 匹配 `model.layers.0.self_attn`；如果同名模块包含其他注意力，只匹配实际 KDA 层。
CP1 选择普通成员，CP>1 选择 CP 成员；不再叠加旧 CP method wrapper。

上例在 CP8 下形成 U2、状态 CP4、组内 AG2 和两个组 owner 的 P2P 链。
CP 总大小由训练的并行配置决定。`state_cp_method` 只选择状态 CP 方式，完整方案还需结合
`ulysses_degree` 和 `allgather_group_size` 判断；例如 `state_cp_method: p2p` 配合 `ulysses_degree: 2`
表示 Ulysses + P2P。模块族的 `chunk_size` 默认 64，融合后端要求 64；eager 可显式指定其他正整数。

| 参数 | 默认值 | 含义与约束 |
|------|--------|------------|
| `backend` | `eager` | 本地 KDA 后端。本地与纯 Ulysses 支持 `eager`；P2P、AG、分组 AG、RD 及其 Ulysses 组合支持 `triton` 和 `ascendc`。 |
| `state_cp_method` | `p2p` | 状态 CP 方式，可选 `p2p`、`allgather`、`alltoallv`、`grouped_allgather_p2p`、`recursive_doubling`、`direct_rd`。 |
| `overlap_ulysses` | `false` | 显式 U 大于 1 时，将五路输入的交换及逆交换和各分支计算重叠。 |
| `p2p_head_chunks` | `1` | Ascend C 状态 P2P 按 head 对 H/dH 分包；不切分 Prepare、S/M/G/N，支持不等宽包，包数不超过 TP/U 后本地 heads。 |
| `ulysses_degree` | `1` | U；正整数，必须整除 CP 大小，且 query/key head 数和 value head 数都必须能被 U 整除。 |
| `allgather_group_size` | `1` | g；每个组内 AllGather 包含的状态 rank 数，必须整除 R。仅用于 `grouped_allgather_p2p`；纯 `allgather` 自动收集整个 R 组，此项保持1。 |

CP8 的常用组合：

| 方式 | `state_cp_method` | `ulysses_degree` | `allgather_group_size` |
|------|---------------------|------------------|--------------|
| P2P | `p2p` | 1 | 1 |
| AG | `allgather` | 1 | 1 |
| Ulysses + P2P | `p2p` | 2 | 1 |
| Ulysses + AG | `allgather` | 2 | 1 |
| RD | `recursive_doubling` | 1 | 1 |
| Ulysses + RD | `recursive_doubling` | 2 | 1 |
| AG + P2P | `grouped_allgather_p2p` | 1 | 2 |
| Ulysses + AG + P2P | `grouped_allgather_p2p` | 2 | 2 |
| 纯 Ulysses | `p2p` | 8 | 1 |

`U=1` 时不做 Ulysses；`U=P` 时状态 CP 大小为 1，只运行本地 KDA。
分组协议在 `g=1` 时退化为 P2P，在 `g=R` 时退化为 AG。
旧 wrapper 已删除；配置统一迁移为完整模块族替换。
`conv_backend` 独立选择卷积；`input_layout: TH` 声明 flat TND 的 token 轴。纯 Ulysses 可使用
`ulysses_degree: null`，采用交换后卷积；整数 `U=P` 保留交换前 halo/卷积调度，详见模块族说明。

## 实验性调度

Ascend C 状态 CP 支持 `state_cp_method="direct_rd"`。它沿倍增距离直接计算外部入口，省去末尾的相邻转发。
正反向使用镜像文档顺序。头、尾文档的收发边独立裁剪。覆盖文档起点的消息只发状态。
默认沿用已绑定的 HCCL 状态组，支持 `reuse_cp_state_on_recompute=True`。改变乘加结合顺序可能改变舍入。

可以在 `bind_parallel` 后、第一次前向前调用
`layer.bind_direct_rd(transport, early=True, shard_group=group)`。资源由调用者创建并保持到所有反向完成。
传输提供方按全局 rank 实现 `validate/post/send/wait`，负责按流排序和接收缓冲的可见性。
`early` 会在本地摘要准备前发布接收区，建议结合文档偏斜情况实测。所有 rank 必须选择一致的传输和调度。
未提供 transport 时使用 batch P2P，不能提前发布。可选的分片组需要按状态组顺序连续分块，组宽为
同时整除状态组大小和本地 value head 数的 2 的幂。分片支持 B=1 的连续序列和等长连续分片的多文档 TND。
组间 RD 按整组覆盖的 token 区间分别规划首、尾文档。组内遇到新文档时清空入口，卡内重置后只使用尾文档的状态。
整组没有跨卡依赖时跳过两次组内交换。其他情况下，组内所有成员都要参加交换，即使某张卡没有接收方。
文档较短时可以省略分片组，直接使用按文档裁剪的 RD。局部两段计算依然只支持单篇 dense 输入。

在 `local_state_mode="single"` 下可显式调用
`layer.bind_direct_rd(shard_group=group, document_routing=True, direct_endpoints=True)`。
两个开关独立，默认均关闭。组宽由预先绑定的 `group` 决定。开启 `document_routing` 后，
单篇序列保留配置的组宽。多篇输入仅在有文档跨越组间边界且覆盖至少三个 rank 时使用分片，
否则直接在原状态组上做裁剪 RD。所有 rank 必须传入相同的全局文档边界。该规则不重排 token，
不在前向创建通信组，也不根据实测耗时选择算法。

用 D 表示一篇文档实际覆盖的状态 rank 数。平坦 Direct RD 沿距离 1、2、4 等直接计算每个 rank 的入口，
最长依赖为 ⌈log₂ D⌉ 轮。D=1 时无收发。D=2 时前向只需从 A 到 B 一跳，反向从 B 到 A 一跳。
组内分片及 Ulysses 的通信另计。

开启 `direct_endpoints` 后，B=1 的非分片路径逐方向检查依赖。只发一次状态、且本方向无接收的 rank
使用原生局部扫描返回的末状态或入口梯度，省去单独计算 S/M 或 G/N。在同一方向既收又发的 rank
仍需生成摘要。直出改变了舍入路径，可能带来小量数值差异。多文档的反向零初态按本地片段数分配。
缓存命中时重算仍复用前向入口，反向通信正常执行。

例如，只有一篇连续文档跨 A、B 两卡时，A 的入口为零，`H_out = S + M H_in` 直接等于局部扫描的末状态。
A 取 FwdH 的最后一项发送，继续使用同一次扫描的局部结果。B 的反向末端梯度为零，
从 Dhu 取得第一项入口梯度发送给 A。H96、128 × 128、FP32 时每个方向仍发送 6 MiB。
即使 D=2，同一卡上若还需接收另一篇文档的状态，当前实现也会保守地生成摘要。

`direct_endpoints="all_starts"` 还允许无上游依赖的文档起点将同一个 H 发往多个倍增距离。
要求每条出边都只需状态，本 rank 无接收。反向在镜像顺序下检查 dH。跨三卡以上的中间 rank
通常仍需 M 或 N。单篇跨八卡时，Direct RD 直接在距离 1、2、4 上求入口，最大距离的消息
只携带状态，省去普通 RD 的相邻转发。该选项不减少 RD 轮次。

入口缓存属于每次 HyperParallel checkpoint 调用。首次前向会按需计算摘要并复制外部入口 H，
零入口可记录为空。重放命中时跳过 S/M 和正向状态交换，仍执行 prepare、局部扫描和输出。
反向 G/N 取决于上游梯度，仍按实际依赖生成。缓存不会跨微批或优化器步骤复用。

对于在数据端允许重排的独立文档，参见[打包示例](../../examples/torch/kda_cp/packing.py)。
在完整的 CPU 行上移动已按文档移位的标签、位置、掩码及 token，重建全局 `cu_seq_lens`，
再交给 `TextParallelBatch`。各源 rank 必须选择同一排列。只启用 RD 裁剪无需改动数据。
可选的 [Ascend 950 CCU 示例](../../examples/torch/kda_ccu/README.md) 展示四包单边链和直接 RD 两种绑定。

显式设置 `ulysses_degree` 大于 1 并启用 `overlap_ulysses=True` 后，dense 训练按 Q、K、V、门控和
β 的顺序提交异步交换，计算输出门控后才消费。反向按相反顺序提交。要求完整的一阶反向，
不支持裁剪分支的局部梯度请求。带文档元数据的输入保留原调度。原有 `ulysses_degree=None` 交换后卷积不适用。

### 局部状态与卷积的可选优化

下面以一个按时间排序的八卡状态组为例。直接使用已经绑定的组即可在组内按 head 分片摘要。
大于八卡时，分别绑定各自连续的八卡子组，子组的进程顺序应与状态组一致，组间仍走 RD。

```python
from hyper_parallel.components.modules import KimiDeltaAttention

layer = KimiDeltaAttention(
    module=source, context={"cp_size": 8}, backend="ascendc",
    state_cp_method="direct_rd", local_state_mode="split_backward",
    reuse_cp_state_on_recompute=True,
    fused_output_gate=True, optimize_conv_halo=True,
)
layer.bind_parallel(binding)
layer.bind_direct_rd(shard_group=layer.state_mesh.get_group())
```

| `local_state_mode` | 执行范围 | 启用入口复用时各 rank 额外保留的上限 |
|---|---|---|
| `single`（默认） | 按一个连续窗口计算 | 1 个入口 |
| `split_backward` | 只把反向 G/N 分成两段，按相反顺序合并，保留单段前向及 Dhu | 1 个入口 |
| `two_segments` | 前向和反向各两段，段间保留真实状态依赖 | 1 个入口，重放时再算前半段摘要 |
| `two_segments` 加 `cache_segment_boundary=True` | 同上，重放时直接使用两个入口 | 2 个入口 |
| `dual_cp` | Ulysses 后将本地序列分成 K 个等长窗口，保留真实段间依赖 | 默认 1 个入口，显式保存全部时 K 个 |
| `dual_cp_scan` | 按段折入 head，反向复用每段转移 | 入口同 `dual_cp`，另存 K 个 FP32 转移矩阵 |

一个 FP32 入口占 `4 × H_local × 128 × 128` 字节。仅在 HyperParallel 外层 checkpoint 作用域内缓存。
未缓存投影。分段要求 Ascend C、direct RD、B=1 的单篇密集序列。默认 K=2。
`dual_cp` 和 `dual_cp_scan` 均支持 `local_segments=2/4/8/16`，要求重排后 T 能被 64 × K 整除
且 H_local × K ≤ 256。多文档 TND 继续选用 `single`。
各段摘要通过树形合并形成一个 rank 级摘要。入口返回后按时间顺序恢复各段的起点。
反向逆序合并。段间保留真实依赖，浮点结合次序可能改变。`dual_cp` 只存 rank 入口时重放会重建前 K−1 段摘要。
在纯 Ulysses 下，`dual_cp` 只做本地分段，不创建额外状态组。例如 CP8 配置
`ulysses_degree=2, overlap_ulysses=True, local_state_mode="dual_cp", local_segments=4`
时，状态组大小为 4。多层可共享预创建的组和传输资源。

实验配置 `local_state_mode="dual_cp_scan"` 保持 rank 级绑定的默认值
`summary_mode="native"` 和 `direct_endpoints=False`。每段从零入口用 FwdH 得 S，
再令已准备的 U 为零、入口为单位阵求 M。反向用零终态 Dhu 得 G，逆序使用各段 M 的转置。
紧凑重放只再算 S，缓存全部入口时两次扫描都能跳过。每卡保留的转移共
`4 × K × H_local × 128 × 128` 字节，K 固定时与序列长度无关。
例如 CP8、`ulysses_degree=8`、H96、每卡 8192 token，重排后 H12，K=16 时摘要按 192 个
逻辑 head、每段 4096 token 执行，保留 12 MiB 转移。原本 head 并行度充足时可能变慢，
请按真实形状核对性能和梯度差异。

`fused_output_gate=True` 选择 FLA Triton-Ascend 的逐 head RMSNorm 和 sigmoid 门控，沿用原始权重与 epsilon。
支持框架的 KimiRMSNormGated 和已有的 FLA sigmoid FusedRMSNormGated。默认沿用源模块实现。
`optimize_conv_halo=True` 使用交换前的 Ascend C 短卷积，在反向把打包的边界梯度加到所属 token，
支持稠密和 TND 输入及一阶梯度。不能与 `overlap_ulysses=True` 同时使用。两个开关默认均关闭。

可选实验配置 `conv_backend="ascendc_triton_bwd"` 保留 Ascend C 短卷积前向，由 FLA Triton Ascend
复用前向保存的激活前张量，联合计算 SiLU 和卷积反向。KDA core 和边界交换调度保持不变，
可配合 `optimize_conv_halo=True` 使用。训练依赖 FLA 的私有接口
`triton_ascend._launch_bwd_coregrid` 及其 `y_linear` 参数，已在 Ascend 950 的一版 FLA 0.6.0 上验证。
接口不兼容时反向会报错。需要原生反向时使用 `conv_backend="ascendc"`。
两个反向实现可能有舍入差异，请按训练任务验证梯度容差。

## 输入与 mesh 约束

- 当前融合 AG 路径面向 Ascend 上的 BF16 训练，key/value head 维度为 128，使用 lower-bounded gate。
- 各 CP rank 的本地序列长度相同；融合算子使用 64-token chunk，定长序列与 TND 文档片段的末尾均可不足一个 chunk。
- 使用一维 CP mesh，rank 自然递增且与序列顺序一致。可以传入根 mesh 的 CP 子 mesh，例如 DP×CP；
  不要求 CP 等于 WORLD，也不要求子组的全局 rank 连续。
- 混合方式需要保留 CP 子 mesh 与根 mesh 的关联，以便一致地创建子组；不支持任意置换 rank，
  用于拆分的最终根 mesh 必须覆盖 WORLD；仅保留一个局部 root 仍不足以安全创建所有兄弟组。
- ShortConv 在原始 CP 序列邻居之间交换 halo，之后才执行 Ulysses，保证卷积边界不随 head 重排而改变。
- 连续等长分片下的 packed/TND 输入见 [TND 上下文并行](linear_attention_tnd_cp.md)。不支持推理缓存；TP/SP 组合使用[模块族布局](linear_attention_module_families.md)。CP 不负责参数梯度归约，
  训练仍需使用框架相应的数据并行与梯度管理配置。

## 显存与选择建议

S 是本地零初态的输出状态，M 是本地片段的状态转移矩阵，G 是反向零边界的梯度摘要。
Triton AG 和分组 AG 都只为每次在途调用保留一份本地 M，反向重新收集 G 与该 M；
前向收集到的 S/M 不跨前反向缓存。融合状态合并算子只改变合并的执行方式，不改变本地 KDA 的 S/M/G 算术。

以 `B=1、H=96、K=V=128` 为例，一份 FP32 状态为 6 MiB；不使用 Ulysses 时，一份 S/M 打包数据为
12 MiB。纯 AG 的接收缓冲区随 R 增长，分组 AG 的接收缓冲区随 g 增长；Ulysses 将每份状态的 head 数
缩小到原来的 `1/U`。这些是状态缓冲区的规模，不代表整层激活显存或整次训练峰值。

选择时应同时考虑 head 整除限制、状态通信的串行长度和临时收集缓冲区：显存充足、状态 CP 较小时可考虑 AG；
需要限制收集规模时可选择分组 AG + P2P；head 数允许时可先加入 Ulysses，缩小状态 CP 的规模。
不同组合会改变浮点计算顺序，不承诺与单卡递推逐位相同；具体训练规模仍需按模型的精度要求选择。

## 本地算子与数值范围

Triton 路径复用 FLA 的 prepare、h、dAv、dhu 和局部梯度算子，自研摘要只输出通信所需的状态。
当前配对验证的 FLA release 为 `v0.6.0` (`413ad2c655ece57b94bc9ddc51fdbd43cf09d984`)；最低版本检查不代表所有后续版本均已验证。
S 按 Ascend FLA h 的 FP32 状态与残差反馈生成，对应零初态 h 的最终状态；G 保留 Ascend FLA dhu
先缩放、再转换矩阵输入 dtype 的顺序，以及两组 K64 的加减组织，对应零终态梯度 dhu 的输出状态梯度。

M 按 FLA CP 的形式先构造每个 chunk 的显式转移矩阵，再以 FP32 链乘，反馈途中不转换为 BF16。
每个程序在 chunk 循环中保留 FP32 转移，只在结束时写出最终结果，避免每个 chunk 显式回写全局内存；编译器仍可能分配临时工作区，
因此本地 M 缓存大小不等于算子的运行峰值。反向复用前向本地 M 的转置；
FLA 通用 CP 则在反向重新生成转移矩阵，两者实数公式等价，但浮点乘法顺序和重算输入可能不同。

S/G 配对参照的是 Ascend 本地 h/dhu，FLA 通用 CP 摘要的舍入组织并不完全相同。零状态配对也不代表
完整 CP 与原生非零状态递推逐位一致：原生 dhu 包含依赖输入状态梯度的 BF16 舍入，而仿射通信通过 G
与 M 转置传播状态梯度。不同 CP 合并顺序也会改变浮点舍入；更换 FLA 实现时需要重新检查配对。

纯 P2P 且初态为零时，第一个状态 rank 不生成或保存没有后续读者的 M；AG 和分组 AG 仍为每个 rank
保存本地 M。状态缓存按调用独立持有，以支持多个在途 forward、逆序 backward 与 checkpoint 重算。

## Recursive Doubling 与 TND

`state_cp_method: recursive_doubling` 使用有序递归倍增传播状态摘要，并按前向缓存的转移计算反向状态梯度。
可与 `ulysses_degree` 组合，`allgather_group_size` 固定为 1；它不使用组内 AllGather。
该选项复用相同的 Triton 本地算子，支持 dense 以及本文关联的
[TND 连续分片](linear_attention_tnd_cp.md)。真实 reset 使用零有效转移，不传播跨文档状态。
TND 入口据此裁剪没有消费者的收发、摘要生产和缓存；无需额外配置，也不改变已有进程组。

规划只读取 CPU 上的真实文档边界。每个 rank 定位尾部文档覆盖的 rank 区间，再保留该区间内有消费者的
倍增轮次及相邻入口交接；反向沿同一计划逆向执行。没有消费者时不生成摘要，也不分配整块零状态占位。
首文档接收和尾文档发送分别判断，rank 内部 reset 不会误删仍然需要的首文档入口。

多层调用应复用同一个 `PackedSequenceInfo`：它的 interval/Ulysses 视图共享一次校验的不可变文档快照，
RD 在有限的 CPU 缓存中复用该快照对应的计划。已有 Kimi runtime adapter 每个 batch 构建一次该对象。
手动调用时可按下面的方式复用；每个新 batch 需构建自己的元数据，不要修改已交给 backward 的索引。

```python
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo

info = PackedSequenceInfo(global_offsets, cp_rank * local_tokens, (cp_rank + 1) * local_tokens)
for layer in local_layers:
    local_hidden = layer(local_hidden, packed_sequence_info=info)
```

只在每层重复传入原始 `cu_seq_lens` 仍然正确，但会重新构建快照，不能获得同批元数据复用的收益。
CPU 计划共享不共享通信缓冲区或反向状态缓存；这些仍按调用独立持有。

通信与缓存按调用隔离，支持反序 backward 和非重入 checkpoint 的验证路径。Triton RD 转移缓存随轮次增长；
AG 的“只留一份本地 M”不能用于估算 RD。当前不支持图捕获、空或不等长 rank；TP/SP 使用上述模块族布局。
底层通信统一使用公开的 `torch.distributed.batch_isend_irecv`，由后端选择内部实现，
框架不按版本或设备型号切换私有 coalescing API。协议资格与整层训练资格应分别判断，
不以对数轮数承诺任意 CP 规模的性能。

## Ascend C Ulysses 后端

纯 Ulysses 可选择 `backend: ascendc`，使用 fla-npu 的本地注意力。
ShortConv 由独立的 `conv_backend` 选择，下例为二者均使用 Ascend C。
依赖与公开算子接口见 [functional 说明](../../hyper_parallel/components/functional/README.md#linear-attention-backends)。

```yaml
plan_overrides:
  - match: "*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.KimiDeltaAttention
        ulysses_degree: 8
        state_cp_method: p2p
        backend: ascendc
        conv_backend: ascendc
```

`ulysses_degree` 等于 CP mesh 大小时，状态通信域大小为 1，仅进行 Ulysses AllToAll。
Ascend C 后端还支持下节的状态 P2P、AG、分组 AG 和 RD。

输入保持原始 Q/K、gate 与 beta logits，Q/K norm、gate 与 beta 的前向由 Prepare 处理。
反向使用保存的归一化中间量；beta sigmoid 反向使用 Torch 的 `aten.sigmoid_backward` 和
Prepare 保存的 FP32 有效 beta，不保留原始 beta logits，不依赖 FLA 辅助算子或设备型号判断。
本地前向保存归一化 Q/K 及其辅助量、V/gate、有效 beta、Aqk/Akk 和真实入口 H；
gk/W/U/qg/kg 与 h/v_new 在前向消费完后释放。反向先由 `chunk_kda_bwd_recompute` 重建 WY，
再由 `chunk_fwd_h` 从保存的入口恢复 h/v_new，这两步不执行状态通信。
该默认保存/重建流程与 Triton 对应；不同后端的有限精度结果不要求逐位相等。
Triton 和原生状态协议可设置 `reuse_cp_state_on_recompute: true`，在外层 checkpoint 重放时复用本次入口 H、
跳过前向状态协议。Triton 同时保留反向所需的前向转移，包括 RD 的活跃逐轮转移缓存。
这不是重新计算本地状态的开关。详见[模块族重计算说明](linear_attention_module_families.md)。

TND 调用传入全局文档 offsets，Ulysses 交换后按完整文档边界执行本地算子。
文档末尾不要求对齐 chunk；同一公开 native 接口负责文档尾块。
各调用独立保存中间量，支持多次前向在途及 checkpoint replay。
初态、终态及其梯度、double backward 暂未开放，缺失能力会明确报错。

## Ascend C 状态 P2P、AllGather、RD 与混合

在具有原生 CP 摘要和独立反向阶段接口的未修改 fla-npu 包上，`backend: ascendc` 支持
`state_cp_method: p2p`、`allgather`、`alltoallv`、`grouped_allgather_p2p` 和 `recursive_doubling`。
它们均可与 `ulysses_degree` 组合；分组方式还使用 `allgather_group_size`。
前述 CP8 配置表中的组合均可使用这一后端。

本地、纯 Ulysses 和各状态协议共用 prepare、h、finalize 及独立的
bwd_recompute、bwd_prepare、dhu、bwd_finalize。
只有状态协议增加 S/M 与 G/N 摘要及通信；不再另设 composite backward 的本地实现。
P2P 在收到入口状态后先计算 `S + M @ H` 并发送，再完成本地 h；反向先计算 `G + N @ D` 并发送，
再完成本地 dhu。接收提前投递，发送缓冲按调用保活至完成，不将完整本地递推放进状态接力链。

普通 AG 收集原生打包摘要，使用原生融合 merge。分组 AG 收集组内摘要，由 owner 执行组间状态接力；
非零组入口的扫描目前使用 FP32 Torch NPU 矩阵乘和加法，不调用 Triton 摘要或扫描算子。
状态 apply 显式关闭 autocast，避免外层 BF16 AMP 降低状态计算精度。反向直接使用原生 N，不再转置 N。

RD 复用现有有序通信域、倍增收发与 reset 规划，前向扫描 S/M，反向在镜像文档顺序中扫描 G/N，
逻辑 peer 再映射回原通信域，不新建反向通信组。N 已是反向转移，不以 M 的转置替代。
真实 reset 删除不相关轮次，没有出口消费者的片段跳过摘要生产；仅需接收的片段仍恢复入口状态。
本版合成使用关闭 autocast 的 FP32 矩阵乘和加法，未接入设备流水。

与 Triton 的本地/各轮 M 缓存策略不同，此路径反向重新生成 G/N，因此不跨前反向缓存 M。
组内 gather、发送状态和接收缓冲只属于当前调用；本地入口 H 保留至正常反向，本地 h/v_new 按需重建。
分组 AG 的临时收集规模为组宽 g，普通 AG 为状态域大小 R；这不代表完整层的峰值显存。

状态路径要求 BF16、Q/K/V 相同 head 数、K=V=128、safe gate 与 BT64。
dense 输入支持 B 大于 1 的 `[B,T,H,128]`：状态 core 在 Prepare 前打包为 `[1,B*T,H,128]`，
用 `cu_seqlens` 分隔每个样本，head 维含义不变。P2P 状态保留 `[B,H,128,128]`，
AG 一次收集后逐样本合并 rank 摘要；公开反向摘要接口逐样本指定窗口。
P2P 分头切片不连续时使用连续收发缓冲，输出与 token 梯度恢复原 batch 形状。
packed TND 仍要求物理 B=1 与连续等长分片，文档片段末尾可不足 64 token；独立 dense 样本不共享递推状态。
连续 TND 分片前向只注入首文档入口，反向只注入尾文档出口梯度；局部打包的 dense 样本各自保留入口和出口梯度。普通 P2P 跳过不跨文档的邻接通信；
分组路径将真实 reset 对应的有效转移清零，不连接不同文档。组 owner 的通信链仍按组执行。

原生依赖与接口要求见 [functional 后端说明](../../hyper_parallel/components/functional/README.md)。
缺少所需接口时明确报错，不会切换到其他后端。

### Release 与可选缓存策略

使用未打补丁的 fla-npu `26.10.0+feature` release，按设备和主机架构选择 wheel，
绑定、launcher 与原生库必须来自同一包。安装和运行时要求见 functional 后端说明。
Prepare 直接消费 BSND 原始输入，保存中间量沿用原生 head-major 布局；最终输出直接请求 BSND，
省去额外转置。V 保存原输入，在反向真正需要时转换。

`state_cp_method: alltoallv` 根据真实 TND 文档收集相关片段，复用原状态组；dense 回到 AllGather。
这只是显式候选：单篇文档跨整个状态组时，最坏缓存仍随组大小增长。

算子内部的 WY 与 h/v_new 重建默认启用，不增加独立重算参数。
外层 checkpoint 仍按框架原有策略重放；已支持的状态协议可通过 `reuse_cp_state_on_recompute`
省去重放中的前向状态摘要与通信，它与算子内部重建是两个独立层次。
