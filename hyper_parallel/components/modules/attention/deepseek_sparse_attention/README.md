# DeepSeek Sparse Attention

`DeepseekSparseAttention` 提供 DeepSeek-V3.2 的稀疏注意力，使用 Indexer 为每个 query
选择参与计算的 key。训练配方通过替换完整的注意力模块接入，支持单卡、KV AllGather 和按文档因果前缀分发的 AllToAllV 上下文并行。
DSA 与 CSA2 共用任务分配、Index K 路由、普通 TND 选择打包和低秩 qr 分发；模型数学分别保留。

## YAML 配置

下面是 TP1、CP2 的配置片段，合入已有模型训练配方；完整示例见
[V3.2 并行配方](../../../../models/deepseek_v32/recipes/train_parallel_offline.yaml)。

```yaml
accelerator:
  tp_size: 1
  cp_size: 2
  sequence_parallel: false

plan_overrides:
  - match: "*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.DeepseekSparseAttention
        kv_cp_size: 2
        kv_cp_strategy: allgather
        cp_comm_overlap: true
```

配置参数写在 HF 整模块替换的 `replace.implementation` 下；原生模型也可直接调用
`DeepseekSparseAttention(config=..., mesh=..., ...)` 模块族工厂，不需要方法替换。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `kv_cp_size` | `1` | 与作业 CP 大小一致。 |
| `kv_cp_strategy` | `allgather` | 保留旧配置兼容；实际 bank 传输由下面两个参数独立决定。 |
| `main_kv_comm` | `all_gather` | 主 latent KV 和 RoPE K：`all_gather` / `all_to_all_v`。 |
| `index_k_comm` | `all_gather` | Index K：`all_gather` / `all_to_all_v`。 |
| `indexer_load_balance` | `none` | 只均衡无梯度的选择计算：`none` / `zigzag` / `greedy` / `hybrid`。 |
| `indexer_balance_block_size` | 未填 | greedy/hybrid 默认 2048；none/zigzag 不应显式填写。 |
| `indexer_zigzag_min_length` | 未填 | hybrid 必填的原文档长度阈值；其他模式不填。 |
| `exclude_indexer_recompute` | `false` | 在 HyperParallel 重计算中复用本次调用的 TopK ID 或 dense 学生统计量。 |
| `indexer_kl_backward` | `false` | 非共享、TP1 稀疏训练时，在 HyperParallel 非重入重计算中将 KLGrad 延至反向执行一次。 |
| `defer_q_absorption` | `false` | 先提交 CP 通信，再做主 Q 与 K 权重的吸收 BMM。要求开启 `cp_comm_overlap`。 |
| `overlap_main_kv_backward` | `false` | 主 dKV 回传期间计算 KLGrad。要求开启 `indexer_kl_backward`、`cp_comm_overlap` 并使用主 KV A2AV。 |
| `early_index_k` | `false` | 在主分支投影前提交 Index K，均衡时在 Q 升维前提交 worker 输入。要求开启 `cp_comm_overlap`。 |
| `early_worker_inputs` | `false` | 先发 worker 输入，再投影并提交 Index K。要求均衡和 `cp_comm_overlap`，与 `early_index_k` 互斥。 |
| `compact_topk` | `false` | 开启均衡时可将远端返回的两个文档内 TopK ID 打包到一个 int32。长文档或奇数列自动回退。 |
| `relay_index_k` | `false` | 跨节点只发送一份重复请求的 K，在目标节点分发。要求均衡、Index K A2AV、通信重叠和节点编号。 |
| `overlap_index_k_backward` | `false` | 用主 Q 吸收的反向 BMM 覆盖 owner dIndex K 回传。要求均衡、Index K A2AV、`overlap_main_kv_backward` 和 `defer_q_absorption`。 |
| `skip_unlogged_kl` | `false` | 未采集稀疏 KL 时，普通训练路径也可跳过 CANN 额外的 FP32 标量计算。仍计算学生梯度。 |
| `indexer_placement` | `none` | 在已有均衡方案上重新分配完整任务组。可选 `rank` 或 `node`。 |
| `indexer_node_ids` | 未填 | `node` 模式必填，按 CP 组内 rank 顺序提供每张卡所在节点的非负整数编号。 |
| `cp_comm_overlap` | `false` | 开启时允许 worker 投影、LI 与 bank 传输重叠；关闭时先消费 bank，再计算。 |

例如，在上面的 TP1/CP2 attention 配置中加入：

```yaml
        main_kv_comm: all_to_all_v
        index_k_comm: all_to_all_v
        indexer_load_balance: greedy
        indexer_balance_block_size: 2048
```

zigzag、greedy 和 hybrid 都为每个 worker 分配恰好 `local_tokens` 个真实查询，
使一次 worker 投影与 owner 投影的行数一致。hybrid 先预留长文档的等长头尾对。
greedy 和 hybrid 把待分配文档的开头余数和短文档按长度降序拼成等长块，
跨文档的块仍逐段保留文档边界。每卡分到相同数量的完整块。
若完整块数不足以再分一轮，预留相应数量的高成本块，与零散尾行一起拼接后按行均分。
不同 worker 的可见 K 长度、片段数和远端收发量仍可能不同。
TopK 回传保留算子给出的槽位顺序。分段变化时，分数相等或极接近的候选可能换序或跨过选取边界。
需要逐位对照时，应从相同初始状态、输入和确定性级别出发，在目标算子版本上逐项检查
TopK、梯度和优化器状态。普通确定性和 Torch-NPU Level 3 可能产生不同的选点。

这些高级 CP 选项当前要求 TP1、CP>1、eager、物理输入 `[1, local_tokens, hidden]`。
普通 AG 路径保留 `[B, local_tokens, hidden]`；若逻辑 batch 大于 1，应先使用经过联合验证的
CP 前展平数据入口，不能仅在本地 attention 内 reshape 来替代全局文档规划。

### 按通信量选择执行卡

`indexer_placement` 适用于非压缩 DSA 的 zigzag、greedy 和 hybrid。它保留每组任务的查询行数、
各文档内的选点区间和原始 owner，只改变整组交给哪张卡。所有 rank 需使用相同的全局文档长度、
并行配置和 SciPy 版本。只有显式启用重排时才加载 `scipy.optimize.linear_sum_assignment`。

- 单机可选 `rank`，最大化执行卡与本地 Q 的交集。这样可同时减少分发和 TopK 回传。
- 多机可选 `node`，同时评估优先留在同一节点的匹配。CP4 跨两台机器且 rank 交错时，
  可设 `indexer_node_ids: [0, 1, 0, 1]`。编号来自实际 CP 组，所有 rank 必须一致。
- 候选与原分配比较 Q 行数，使用 Index K A2AV 时还计算 worker 和 owner 所需前缀的并集。
  分别检查总远端行数、最大单卡收发和最大点对点传输。节点模式还检查对应的跨节点指标。
  所有指标均不增加且至少一项下降才接受。该评分比较直发流量。重排和下述中继可以独立启用。
- 输入、TopK 返回及 Index K 前向遵循相同的置换。主 KV、owner 上的 SFA/KL、dIndex K
  的反向路由不变。首次规划有额外 CPU 成本，相同几何与拓扑复用缓存。

### 可选的两阶段 Index K 通信

在非共享 TP1 稀疏 DSA 上使用以下示例。节点标签必须和真实 CP 组内顺序一致。中继本身不需要 SciPy。

```yaml
kv_cp_size: 4
cp_comm_overlap: true
indexer_load_balance: greedy
index_k_comm: all_to_all_v
indexer_node_ids: [0, 1, 0, 1]
early_index_k: true
relay_index_k: true
```

若同一源分片上属于同一文档的 K 前缀被目标节点的两张卡分别请求 100 和 600 行，
源端只向需要 600 行的卡发送一次。该卡保留自己的 600 行，向同节点另一张卡转发前 100 行。
首轮跨节点传 600 行，第二轮节点内传 100 行。源端与目标端本来就在同节点的需求也放在第二轮。
最后按直接 A2AV 的源顺序恢复行，沿用同一套 LI 紧凑下标和 owner KL 视图。
两轮都使用现有 CP 组，第二轮跨节点的有效行数为零。所有 rank 都要参与，含没有收发数据的 rank。

没有跨节点重复请求时，全组回到单轮直发。启用 TopK 复用后的重放仅传 owner 的 KL 前缀，
反向仍直接回到原 owner。主 KV、worker 输入和 TopK 均不经过这个中继。
这项策略增加一次集体通信、打包以及恢复操作，适合比较跨节点带宽受限且有大量共享前缀的配置。
调用者需保证所有 CP rank 的文档边界、节点编号和开关相同。

TP 度和总 CP 度仍写在 `accelerator` 中，改 `accelerator.cp_size` 时须同步改 `kv_cp_size`。
`*.self_attn` 匹配完整的注意力模块，框架自动选择本地或上下文并行实现；
通用规则见 [Attention YAML 配置通用规则](../README.MD#yaml-配置通用规则)。

## 参数切分：sparse_attention_sharding

[`sparse_attention_sharding`](deepseek_sparse_attention_family.py) 声明参数和输入输出的并行布局。
下面是 TP > 1 时的参数切分方式，线性层权重的形状为 `[输出维, 输入维]`：

| 参数 | TP 布局 | 切分方式 |
| --- | --- | --- |
| `q_b_proj`、`kv_b_proj` | `Shard(0)` | 按输出维切分，每张卡负责部分主注意力头；若有 bias 则同样切分 |
| `o_proj.weight` | `Shard(1)` | 按输入维切分，与本卡负责的注意力头对应 |
| `o_proj.bias`（若有） | `Replicate()` | 在 TP 组内复制 |
| `linear_qkv`、`q_a_layernorm`、`kv_a_layernorm` 的全部参数 | `Replicate()` | 低秩投影和归一化保持完整 |
| `indexer.wq_b`、`indexer.wk`、`indexer.k_norm`、`indexer.weights_proj` 的全部参数 | `Replicate()` | Indexer 在 TP 组内复制，保留完整的 Indexer 头 |

CP 按序列维切分输入和输出，不切分参数。例如 TP2 × CP2 时，每张卡负责一半主注意力头和
一半 query token，Indexer 仍保留完整的头数。TP1 时所有参数都不做 TP 切分。

表中描述的是计算布局；启用 FSDP 后，参数的存储分片仍由 FSDP 管理。

## 前向、梯度与公共计划

1. `preflight_attention` 将完整文档边界与本 rank 的 Q 相交，生成原 owner 的因果 K 前缀。
   同一文档跨原 batch 行时保留重复前缀，反向仍累加所有贡献。
2. `prepare_attention_inputs` 生成主 Q/latent KV/RoPE K，以及可微的 owner Index K/weights。
   sparse 均衡且开启 overlap 时，owner Index Q 的投影与 RoPE 留到 TopK 返回提交之后；其他路径在此完成。
3. CP 成员借用 `CPBatchPlan(ratios=(1,), windows=())`：公共模块负责文档路由、任务分配、pack 缓存；
   不重复实现 CSA2 的规划，不引入 CSA2 的压缩或 SWA；DSA 的 Full/Shared 角色沿用主干实现。
4. 均衡开启时，`launch_indexer_inputs` 发送 detached qr、weights 和原位置 cos/sin；worker 重投影 Q，
   用 `dsa_indexer_packed` 选择，`launch_result` 返回 TopK。等 dtype 字段共用一次输入传输，
   不同 dtype 保留各自精度。TopK 保持文档内 ID、原槽位和 `-1`，不额外排序。
5. Index K A2AV 合并 worker 与 owner 的请求；worker 只读无梯度 bank，KL 保留 owner 的可微前缀。
   main KV 按 owner 文档前缀发送。两个路由独立，不能用 worker 的分配替代主 attention 布局。
   main KV 和未均衡 Index K 使用公共可微 A2AV；均衡 Index K 才使用 owner KL 区间的受限反向。
6. SFA 与 teacher/KL 复用连续主 Q/RoPE Q；DSA 消费端不再产生随后被切掉的零 padding 尾部。
   公共 `deepseek_sparse_attention_absorbed` 接口仍默认保留旧输出宽度。
7. 默认由现有通信 autograd 实现反向传输和多源 SUM。SFA 优先使用支持 `value=None` 的
   TorchNPU 或扩展接口，直接返回合并的 dK，避免分别转低精度再相加。BF16 舍入可能与旧求和不同。
   单独使用 SFA 时，若 TorchNPU 要求显式 V 且未安装扩展，则保留传两份 K 并相加 dK、dV 的路径。
   LI、SFA 和 KL 由 OpSelect 分别选择实现，做性能对照时应记录实际后端。

### 前向通信与计算顺序

以下为稀疏训练、非共享 Indexer、开启均衡及 `cp_comm_overlap=True`、两个提前发送选项均关闭的首次前向。

1. 本地 `linear_qkv` 一次生成低秩 Q、latent KV 和 RoPE K。Q 归一化后经 `q_b_proj` 升维，
   再把 `kv_b_proj` 的 K 权重吸收到主 Q。KV 归一化、主 Q/K 旋转和 Index K、weights 的准备
   也在通信前完成。开启 `defer_q_absorption` 时，将吸收 BMM 移到第 2 步的通信提交之后、
   第一次等待之前。其余投影和旋转仍在提交前完成。
2. 依次提交 worker 输入、Index K、主 latent KV、主 RoPE K。后两者复用路由，各自通信。
   输入到达后，worker 从 qr 重投影 Index Q 并旋转，此时 Index K 和主 KV 都可能还在传输。
3. worker 等到 Index K 即可做 Lightning Indexer（LI）选点。LI 无需主 KV，能覆盖主 KV 的剩余传输。
   若主 KV 已完成，二者的实际重叠为零。若主 KV 仍在传输，同组 TopK 回传可能排队。
4. 提交 TopK 后，原 Q 所在的 owner 计算可微的 Index Q 和 RoPE，并将主 Q 及其旋转分量整理为连续布局。
   这里只整理主 Q 的布局，不重复主 Q 的投影。随后取回主 KV 和 TopK，再执行 SFA。
   SFA 的输出经 `kv_b_proj` 的 V 权重恢复值向量，最后做输出投影。

设置 `early_index_k: true` 后，前两步改成下面的调度。它与 `defer_q_absorption` 可以独立使用。

1. 从 `hidden_states.detach()` 计算 Index K 的投影、归一化和 RoPE，立即提交 Index K。
2. 计算 Indexer weights、共享 `linear_qkv` 和低秩 Q 归一化。qr 就绪后提交 worker 输入。
3. 计算 `q_b_proj`、主 KV 归一化和主 Q/K RoPE。若有中继，先提交节点内转发，再提交两笔主 KV。
4. 若开启 `defer_q_absorption`，在通信提交后计算主 Q 吸收 BMM。worker 拿到输入即可重投影，
   等到 Index K 后选点。TopK 回传后的 owner 计算顺序保持不变。

设置 `early_worker_inputs: true` 且关闭 `early_index_k` 时，先执行上述第 2 步，再执行第 1 步。
当两笔传输共用通信流且 Index K 较慢时，worker 可以先恢复输入并投影 Index Q，在 LI 前才消费 Index K。
当 Index K 能在低秩投影期间传完时，先发送它也可能更合适。复用缓存 TopK 的重放保持前向的投影顺序，
跳过 worker 分发、LI 和 TopK 回传。

`compact_topk: true` 使用全组相同的文档长度判断返回格式。最长文档不超过 65535 且 TopK 为偶数时，
将文档内 ID 范围 `[-1, 65534]` 平移到 signed int16，每两个槽位按位组成一个 int32 传输。
owner 恢复原 dtype、原顺序与所有 `-1`，旁路行不编码。超出边界时整组保留原格式。
它只减少远端 TopK 有效载荷，编码、解码与临时缓冲仍有成本。

以上选项均沿用已有 CP 组和通信流。提前发送 Index K 也可能让 worker 输入排在其后，
要比较最慢卡完成 LI 和 SFA 的时间。中继使用前先核对跨机传输减少是否抵消节点内代价。

关闭均衡时没有 worker 输入和 TopK 回传，owner 用本地 Index Q 选点。开启通信重叠时，
LI 同样可以与尚未完成的主 KV 通信重叠。反向的提交顺序由独立的反向选项控制。

dense warm-up 不执行 worker LI/TopK，自动使用有效 `mode="none"` 的计划；主 KV 和 Index K
的传输选项仍生效。切到 sparse 后恢复配置的选择策略。dense KL 本身的均衡不在此次功能中。

`packed_document_plan` 在 CPU 上根据全局文档边界和本 rank 的分片计算 Q 交集与因果 K 前缀。
它按边界、批大小、分片长度和 CP 拓扑缓存，文档边界改变时重新计算。
DSA 复用文档计划中已校验的长度元组，跨层命中时省去逐个文档的类型与正值检查。
直接向 `prepare_cp_batch` 传入原始长度时仍逐项校验。新计划在计算边界时检查总长能否按 CP 等分。
不可变 `CPBatchPlan` 仅含主机端文档与路由，可跨层复用；调用者可通过 `cp_batch_plan` 传入。
模块校验完整长度、CP size/rank 与选项，拒绝过期计划。长度 tensor 的有界缓存按完整端点、设备和
创建 stream 区分，并兼容 inference 后训练。这里未接入 Trainer 预取，不保存训练激活，也不改变
数据迭代器和断点续训游标。

## Indexer 重计算

在 attention 的 `implementation` 下设置 `exclude_indexer_recompute: true`，并使用 HyperParallel
的 eager checkpoint。这个选项本身不会启用重计算。所有 CP rank 应使用相同配置。

- 稀疏训练按本次调用保存原 query 顺序的 int32 TopK ID。重放跳过 LI，开启均衡时也跳过
  worker 输入分发、重投影和结果回传。异步句柄和 worker 激活不跨重放复用。
- 均衡且 `index_k_comm: all_to_all_v` 时，首次前向发送选择和 KL 所需前缀的并集，
  重放只发送原 query 所在 rank 的 KL 前缀。反向仅回传这部分梯度，K 的源 rank
  将低精度的本地与远端贡献用 FP32 累加，最后转回输入梯度的类型。
  非共享 TP1 开启 `cp_comm_overlap` 时，重放仍先提交 Index K，再提交主 KV。
  此时无需等待 Index K 选点，可以先算 owner Index Q、整理主 Q 布局并取回主 KV，
  再取回 Index K。两组通信都在本次 attention 的交换阶段内完成。
  `all_gather` 的通信范围不变。owner 学生投影和主 attention 仍参与重计算。默认也重算 KL。
- Dense warm-up 仅复用本层学生分数的 FP32 最大值和指数和。不同层的主 attention 和 teacher 仍独立计算。

以每卡 8192 个 query、TopK 2048 为例，每个独立选择保留 64 MiB 的 ID，
dense 单个 Index K 头的统计量合计 64 KiB。按同时在内存中的层和 micro-batch 估算容量。
默认关闭，普通 Torch checkpoint 不会复用这些结果。

## 在反向计算稀疏 KL

在 attention 的 `implementation` 下可独立配置以下两项，默认均为 `false`。

```yaml
exclude_indexer_recompute: true
indexer_kl_backward: true
```

第一项复用选点，第二项把稀疏 KL 延后到反向，按采集需求求值。后者适用于 HyperParallel 非重入 eager
checkpoint 中的非共享 TP1 稀疏训练，需要主机端 TND 累计长度和可训练的学生投影。
未重计算、重入 checkpoint、IndexShare、TP 多卡、dense warm-up 和评估均沿用原路径。

开启第二项且满足条件时，首次前向和重放都只连接辅助梯度。反向通过 checkpoint 恢复学生输入、
已截断梯度的教师输入、TopK 和 softmax 统计。每次反向只计算一次 KLGrad。
梯度只传给学生 Q、K 和 weights，沿用现有辅助损失缩放、CP 归约和参数梯度钩子。

CANN 分支在无需记录时用 `dsa_indexer_kl_packed_grad` 返回三组学生梯度，跳过独立的 FP32 标量计算。
采集时仍走 `dsa_indexer_kl_packed`，按原公式计算真实标量。native 后端仍通过原生 KL 求导。
公开 loss 接口的结果和返回时机均保持不变。

普通前向或未启用重计算时，`skip_unlogged_kl: true` 可单独应用于非共享 TP1 稀疏训练。
`aux_loss_auto_scale` 只需要学生梯度，内部 `dsa_indexer_kl_packed_edge` 跳过额外的标量求值。
该内部返回值不能用于日志。需要读 KL 时使用下面的 `capture_dsa_kl()` 或公开标量接口。
显式采集时仍计算 FP32 teacher 与 student 的稳定 KL，保留同一融合梯度与缩放。
dense warm-up、IndexShare、TP 多卡和评估不使用这个开关。

在该路径上，启用 `overlap_main_kv_backward` 且主 KV 需要跨卡交换时，单个一阶反向节点按以下顺序执行。

1. 使用本次 SFA 的输出、最大值和指数和计算主 Q、latent KV 与旋转分量的梯度。
2. 先发 RoPE K 梯度，再发 latent KV 梯度。两笔 A2AV 都使用原前向的逆向 splits。
3. 计算学生 KLGrad，必要时计算稳定标量。退出该节点前等待两笔请求，异常路径也会等待。
4. 普通 autograd 继续执行主 KV 本地旁路和打包的反向，按原数据类型累加。

如需继续覆盖 dIndex K，额外设置 `overlap_index_k_backward: true` 与 `defer_q_absorption: true`，
并开启均衡及 Index K A2AV。KLGrad 生成学生梯度后只发原 owner 的 dIndex K，
同一反向节点执行主 Q 吸收的两笔 BMM，分别返回吸收前的 Q 梯度与 K 升维权重切片的梯度。
退出前等待 dIndex K，在源端按原顺序以 FP32 累加 BF16 贡献，再转回输入精度。
这个分支自行连接吸收前的 Q、权重切片与原始 Index K，避免普通 autograd 重复执行 BMM 反向和通信。

仅用于完整的一阶训练反向。主 KV 全部在本地或延后 KL 的条件不满足时，沿用普通反向。
`defer_q_absorption` 独立控制前向及重放的 BMM 时机，适用于开启 CP 重叠的非共享 TP1 稀疏路径。

每个微批可按需采集稀疏 KL，在反向完成后按首次前向的调用顺序读取。

```python
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.deferred_kl import capture_dsa_kl

with capture_dsa_kl() as records:
    loss = forward_loss(batch)
loss.backward()
```

`record.value` 是本 rank 的 KL 均值，已乘辅助损失系数，未乘反向缩放。尚未计算时为 `None`。
`record.rows` 是原算子处理的 Q 行数，包括送入的补齐行。采集本身不发起通信。
按行汇总时，在同一层分别累加 `value * rows` 和 `rows` 后再相除。

## 验证边界

CPU/Gloo 可验证路由、ID、空 worker、共享前缀梯度及重计算。它不能验收原生 LI、SFA tiling、
HCCL 掩盖或 FSDP 的硬件性能。切换 AG/A2AV 或共享 KV 归约时，应同时对照 FP32 参考与训练指标，
不要通过降低累加精度来复刻 BF16 通信的舍入。算子依赖见
[functional README](../../../functional/README.md#deepseek-v32-dsa)。

## 主干跨层 IndexShare

IndexShare 在同一次模型前向中复用主干层的 Indexer 选择结果。每组的 Full 层计算 Indexer 投影和 Top-K，
后续 Shared 层使用同一组的 Top-K，因此只在 Full 层创建 Indexer 参数。每层都计算自己的主注意力 Q、KV、
注意力权重及输出投影。未配置共享时，各层运行独立的 Indexer。

### 配置与模型接入

接入方可用角色列表或周期配置生成每层的共享计划。下面是模型构建器处理的配置示例。

```yaml
dsa_index_topk_freq: 4
dsa_index_share_loss: served
```

频率 `4`、偏移 `0` 时，每组按 `[full, shared, shared, shared]` 排列。角色列表可指定不等长的组，
例如六层模型可配置 `[full, shared, shared, full, shared, full]`。每个 `full` 开始一个新组。

| 模型 config 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `dsa_indexer_types` / `indexer_types` | 未设置 | 角色列表长度须等于 `num_hidden_layers`，首项须为 `full`，其余项为 `full` 或 `shared` |
| `dsa_index_topk_freq` / `index_topk_freq` | 周期模式下为 `4` | 相邻 Full 层的周期长度，须为正整数。设为 `1` 时各层均为 Full |
| `dsa_index_skip_topk_offset` / `index_skip_topk_offset` | 周期模式下为 `0` | 周期偏移，须为非负整数。例如频率 `4`、偏移 `3` 时，Full 层位于 `0、1、2、6、10…` |
| `dsa_index_share_loss` | `served` | `served` 使用组内各层的 teacher，`leader` 仅使用 Full 层的 teacher |

显式角色列表优先于周期配置。同一设置同时提供两种字段时，非空的 `dsa_` 字段优先。频率或偏移任一项
显式配置即可选择周期模式。

Attention 初始化时根据模型配置和全局层号确定本层的 Full/Shared 角色、Indexer 参数归属和 KL 系数。
启用共享的模型前向从 `index_state = None` 开始，逐层读取并传递状态。Full 层产生新状态，
Shared 层返回同一个状态。

```python
from hyper_parallel.components.modules import DeepseekSparseAttention

attentions = [
    DeepseekSparseAttention(config=config, layer_idx=layer_idx)
    for layer_idx in range(config.num_hidden_layers)
]
```

启用共享时，attention 接收 `index_state` 并返回 `(output, None, index_state)`。普通组件构建
保持 `(output, None)`。当前交付 DSA 组件接口，GLM-5.2 的模型接入将在后续适配中使用该接口。

### KL 监督与 dense warm-up

Top-K 从计算图分离。`served` 将 `dsa_loss_coeff` 按实际组大小分摊到每层，最后一组也使用实际层数。
每层用自身注意力作为 teacher，对 Full 层保留计算图的 Indexer 投影计算 KL，梯度回到该 Full 层的 Indexer。
`leader` 由 Full 层独立使用完整的 loss 系数，Shared 层的 Indexer loss 系数为零。
评估模式、冻结 DSA 或有效系数为零时，跳过 Indexer KL。

Dense warm-up 中，各层计算自己的 dense attention，组内跳过 Top-K 选择。`served` 继续复用 Full 层的
Indexer 投影。仅当本层有效 KL 系数非零时，dense 路径才准备 FlashAttention 的 softmax max/sum。

### 并行、权重与验证范围

- CP 下，Full 层按配置交换 Indexer Key、主注意力 latent KV 和 RoPE Key。Shared 层仅交换自己的后两路
  张量，并消费本 rank 的 Top-K 行。组内各层须使用相同的 query 切分、packed 文档边界、key 顺序、
  `index_topk` 和 dense/sparse 阶段。均衡仅发生在 Full 层，Shared 层不重复投影、分发或调用 LI。
- 共享组须位于同一流水线 stage。启用 activation checkpoint 时，使用 `use_reentrant=False`，将本次
  forward 的状态作为显式参数交给重计算。
- 共享配置决定参数树。加载全 Full 的 HF 权重时，Shared 层原有的 `indexer.*` 权重不再有目标参数。
  Shared 布局保存的 checkpoint 缺少相应权重，恢复训练须保持相同的角色配置。
- 主干共享支持训练时的 Local 和 CP 路径。Top-K offload 和推理 KV cache 属于独立的执行场景。
- [单元测试](../../../../../tests/ut/components/modules/test_dsa_indexer_share.py)覆盖默认兼容性、Top-K 复用、
  参数归属、loss 系数、forward 状态隔离、重计算前向和梯度，以及模拟 CP gather。真实多卡 CP 数值与吞吐需在目标环境验证。
