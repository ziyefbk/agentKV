# AgentKV 完整方案说明书（v6 审计定稿版）

---

## 一、问题定义与 30 秒全流程速览

在智能体实时代码工作区、长轨迹中段压缩与动态核心记忆更新中，上下文发生**中段原地改写**：
$$X_{\text{old}} = P \oplus E_{\text{old}} \oplus S \;\longrightarrow\; X_{\text{new}} = P \oplus E_{\text{new}} \oplus S \oplus Q, \qquad \Delta = |E_{\text{new}}| - |E_{\text{old}}| \in \mathbb{Z}$$
记旧/新后缀起点为 $s_{\text{old}} = |X_{\text{old}}| - |S|$ 与 $s_{\text{new}}$；公共前缀长度严格受限于 $|P| \le \min(s_{\text{old}}, s_{\text{new}})$（保证纯插入 $|E_{\text{old}}|=0$ 或纯删除 $|E_{\text{new}}|=0$ 绝不越界吞入旧后缀 $S$）：
- **公共前缀 $P$**：字节未变，原生复用；
- **新编辑区 $E_{\text{new}}$**：走 SGLang 正常预填充真算；
- **未改动长后缀 $S$**：位置整体平移 $\Delta$，按名义预算 $\rho = 15\%$ 划分为与本次编辑无关的**冷段（`RelocateSpan`，至多 4 段）**与直接/间接依赖编辑内容的 **1-hop / 2-hop 热段（`PrefillSpan`）**。

### AgentKV 的完整三步闭环

| 阶段 | 做什么（极简动作） | 实测开销 |
|---|---|---|
| **Stage 0：Turn 0 异步留快照** | 预填充旧序列时，在独立 CUDA 拷贝流异步卸载 Full 层 $(K^{\text{old}}, V^{\text{old}})$ 与 Hybrid GDN 层块内检查点 $(S_c^{\text{old}}, \mathrm{Conv}_c^{\text{old}})$ 至主机锁页内存（`side_device=pinned_cpu`）。 | 常驻 GPU 侧存 **`0.0 MB`**（首轮 `+5.1%–11.5%`，1 次编辑即回本） |
| **Step 1：Turn 1 零探针选热块（`ZPA-K`）** | 算完 $E_{\text{new}}$ 时读取 $L_s=8$ 个采样 Full 层旧键与新编辑键 $\to$ **fp64 相位去 RoPE** $\to$ **2D 切块逐 token 最大跨编辑余弦亲和（工作块 $\le 128\text{ MiB}$）** $\to$ **总体标准差 Z-Score 选 $k=\max(1,\mathrm{round}(\rho B))$ 块**并合并 $\le 256$ 短缝。 | `0` 探针 / `0` 学习权重（~12K 耗时 `5.7–24.5 ms`；24K–30K DMA `94–116 ms`） |
| **Step 2：Turn 1 双架构对称修复** | • **热段（名义 $\rho=15\%$）**：走 SGLang 原生 FlashInfer/Triton 真算（48 层 Hybrid 可选顺延 $H_{\text{decay}}=1536$）；<br>• **冷段**：`0` 次层前向！**Full 层**拷回 $(V^{\text{old}}, R(\Delta)K^{\text{old}})$；**GDN 层**直接恢复双快照 $(S_v^{\text{old}}, \mathrm{Conv}_v^{\text{old}})$（`gdn_none`），`save_as` 迁移新坐标系历史。 | 单次编辑 Turn-1 加速 **`1.24×–3.90×`**（$\rho=10\%$ 达 `4.97×`） |

---

## 二、Stage 0：Turn 0 零额外内核异步锁页内存捕获

![原理图 2：Full-Attention 旧 KV vs 新 KV 与冷热段拼装](diagrams/fig_p2_full_attn_kv_reuse.png)

在 Turn 0 预填充旧请求 $X_{\text{old}}$ 时，AgentKV 在独立 CUDA 拷贝流配合 `record_stream` 异步保存两类快照，**零自定义 CUDA 内核、零额外模型 FLOPs**：
1. **Full-Attention 层**：备份序列 $(K^{\text{old}}, V^{\text{old}})$ 至主机锁页内存（`0.0 KiB/tok` 常驻 GPU 侧存副本）。
2. **Hybrid Linear-Attention（GDN）层**：
   - SGLang 默认以 `chunked-prefill-size = 1024` 调用原生 Triton 核 `chunk_gated_delta_rule`，其内部每 64 个 token 物化一次中间状态 `h`；
   - 直接在对齐网格 $c \in \{64, 128, \dots\}$（默认 `stride = 256`）切片两项马尔可夫边界初值（在 `none`/`frozen` 模式下 `LayerHistory` 分配 `0` 个 GPU 张量）：
     - **$S_c^{\text{old}} \in \mathbb{R}^{H_v \times d_v \times d_k}$**（`bfloat16`）：位置 $c$ 的 GDN 循环状态矩阵；
     - **$\mathrm{Conv}_c^{\text{old}} \in \mathbb{R}^{D_{qkv} \times 3}$**：位置 $[c-2, c-1, c]$ 的卷积前投影特征 `mixed_qkv`。

---

## 三、Step 1：二维切块零探针跨编辑键空间路由（`AgentKV-ZPA-K`）

![原理图 1：零探针 AgentKV-ZPA-K 热点块定位](diagrams/fig_p1_zpak_routing.png)

均匀采样 $L_s = 8$ 个 Full-Attention 层，在 $B = \lfloor |S|/256 \rfloor$ 个完整块上批量执行 3 步运算（余数尾段不参与打分，末尾 `tail_tokens=16` 固定预填充保护）：

1. **fp64 相位去 RoPE 逆旋转与 $L_2$ 归一化**（消除 32K+ 长位置 float32 相位舍入损失，支持 Full-RoPE、25% Partial-RoPE 与 Llama-3 分段频率缩放）：
   $$\tilde{k}_{m,p} = R_{\text{fp64}}(-p)\,k_{m,p}, \qquad \hat{k}_{m,p} = \frac{\tilde{k}_{m,p}}{\|\tilde{k}_{m,p}\|_2 + \epsilon}$$
2. **二维切块（$c_s=2048, c_e=256$）逐 token 最大跨编辑余弦亲和**（单个瞬时 FP32 相似度切块恒 $\le 128\text{ MiB}$，堆叠后缀键本身为 $O(M|S|D)$；`ZPA-K` 在线打分无标签、无探针且仅读 $K$；纯插入置 $a^{\text{old}}\equiv 0$，纯删除置 $a^{\text{new}}\equiv 0$）：
   $$a_{m}^{\text{old}}(t) = \max_{e \in E_{\text{old}}} \langle \hat{k}_{m,t},\ \hat{k}_{m,e}\rangle, \qquad a_{m}^{\text{new}}(t) = \max_{e \in E_{\text{new}}} \langle \hat{k}_{m,t},\ \hat{k}_{m,e}\rangle, \qquad \delta_{m}(t) = \left|a_{m}^{\text{new}}(t) - a_{m}^{\text{old}}(t)\right|$$
   每块提取 8 维针孔统计量（$\mathrm{top4}$ 为块内前 4 大值均值）：
   $$f_{b,m}^{(K)} = \Big[\max(a^{\text{old}}),\ \mathrm{top4}(a^{\text{old}}),\ \mathrm{mean}(a^{\text{old}}),\ \max(a^{\text{new}}),\ \mathrm{top4}(a^{\text{new}}),\ \mathrm{mean}(a^{\text{new}}),\ \max(\delta),\ \mathrm{top4}(\delta)\Big]$$
3. **总体标准差 Z-Score 融合与跨卡归约**（$B=1$ 或零编辑直接置 $0$，彻底消除单块 `NaN`；$B\ge 2$ 用总体标准差 $\sigma_c$，$\epsilon=10^{-5}$）：
   $$Z_{b,c} = \frac{F_{b,c} - \mu_c}{\sigma_c + \epsilon}, \qquad \bar{Z}_b = \frac{1}{8M}\sum_{c=1}^{8M} Z_{b,c}, \qquad s_b = \frac{\bar{Z}_b - \mu_{\bar{Z}}}{\sigma_{\bar{Z}} + \epsilon}$$
   选取 $k = \max(1, \mathrm{round}(\rho B))$ 个热块，合并 $\le 256$ 短缝，冷段向内对齐至各层实存检查点交集 $\mathcal{C}$、剔除 $\le 256$ 短冷岛并保留至多 $K_{\max}=4$ 个最长冷段 `RelocateSpan`。

---

## 四、Step 2：双架构对称冷/热段修复与条件收缩界

![原理图 3：Hybrid Linear-Attention (GDN) 冷热交替接力](diagrams/fig_p3_linear_gdn_relay.png)

![原理图 4：(S_v^old, Conv_v^old) 的物理含义与公式填空位置](diagrams/fig_p4_gdn_snapshot_math.png)

### 命题 1：GDN 冷段微扰收缩界（区分衰减上界 $\bar{\alpha} < 1$ 与预算 $\rho$）
记单步转移 $A_t = \alpha_t(I - \beta_t k_t k_t^\top)$（$\alpha_t = e^{g_t} \le \bar{\alpha} < 1$）、写入 $B_t = \beta_t v_t k_t^\top$、右乘跨度算子 $\Phi_{u\to v}^{\text{old}} = A_{u+1}^{\text{old}}\cdots A_v^{\text{old}}$。在局部微扰 $\|\delta A_t\|_2 \le C_A\varepsilon, \|\delta B_t\|_F \le C_B\varepsilon$ 与有界前态 $\|S_t^{\text{new}}\|_F \le M_S$ 下：
$$S_v^{\text{new}} = S_v^{\text{old}} + \underbrace{\Delta S_u \cdot \Phi_{u\to v}^{\text{old}}}_{\le \|\Delta S_u\|_F \cdot \bar{\alpha}^{v-u}} + \underbrace{\mathcal{E}_{u\to v}}_{\le \frac{M_S C_A + C_B}{1-\bar{\alpha}}\varepsilon}$$
- **默认零公式快照恢复 `gdn_none`**：在冷段出口 $v$ 直接恢复 $(S_v^{\text{old}}, \mathrm{Conv}_v^{\text{old}})$，完整保留冷段近期记忆；即使对比一阶迹衰减 `meanfield` $\widehat{\Phi}^{\text{mf}}_{u\to v} = \exp(\sum_{t=u+1}^v [g_t - \beta_t/d_k])I$，实测在 Hybrid-9B 六项基准上 6/6 不劣于或更优（Turn-1 TTFT 降低 `0.8%–13.2%`），并在 48 层 `Qwen3.6-27B` 上领先 `+2.50 pp`。
- **可选视野 $H_{\text{decay}}$**：针对 48 层 `Qwen3.6-27B` 慢衰减头（偏置级 $\tau_{95}(h) = \ln 20 / [\exp(A_{\log,h})\mathrm{softplus}(b_{\Delta t,h})]$），设置 `post_repair_horizon = 1536` 可在多跳问答上进一步提升 `2WikiMQA` (`+1.89 F1`) 与 `MuSiQue` (`+1.67 F1`) 并双双超越 Stock。

---

## 五、核心验证结论汇总（全部可由 `results/provenance_master.json` 直接复算）

### 5.1 三类中间可变智能体工作流基准（`pinned_cpu, stride=256`，`0.0 MB` 常驻 GPU 侧存）

| 工作流基准（链式评测规模） | 模型 | `Stock` (100%) | `Append+Radix` | `SCR` (0%) | `AgentKVShift` | **`AgentKV` (`ZPA-K + gdn_none`)** |
|---|---|---:|---:|---:|---:|---:|
| **Letta-8Turn** (`<core_memory>` 8 轮交替覆写) | `Qwen3-8B` (320 轮) | 80.00% (`1.00×`) | 59.06% (`-20.9 pp`) | 50.31% (`T7=22.5%`, `2.86×`) | 50.31% (`0.56×`) | **79.38% (`T7=80%`, `+20.3 vs Append`, `2.02×`)** |
| **Letta-8Turn** (`<core_memory>` 8 轮交替覆写) | `Llama-3.1-8B` (320 轮) | 81.25% (`1.00×`) | 50.31% (`-30.9 pp`) | 50.00% (`T7=10.0%`, `4.51×`) | 49.69% (`0.97×`) | **77.50% (`T7=65%`, `+27.2 vs Append`, `2.69×`)** |
| **Letta-8Turn** (`<core_memory>` 8 轮交替覆写) | `Qwen3.5-9B` (320 轮) | 90.00% (`1.00×`) | 69.06% (`-20.9 pp`) | 56.25% (`T7=12.5%`, `3.07×`) | 55.62% (`0.73×`) | **87.19% (`T7=72.5%`, `+18.1 vs Append`, `1.70×`)** |
| **Letta-8Turn** (`<core_memory>` 8 轮交替覆写) | `Qwen3.6-27B` (160 轮) | 96.25% (`1.00×`) | — | 51.25% (`T7=5.0%`, `8.06×`) | — | **96.88% (`>Stock`, `+45.6 vs SCR`; `H=0: 2.56×`, `H=1536: 2.32×`)** |
| **Letta-LoCoMo** (ACL'24 多会话 QA, EM / F1) | `8B / Llama / 9B` (357 题) | 42.52 / 40.81 / 36.56 F1 | `+1,083~1,111` 膨胀 tok | 41.69 / 41.00 / 34.91 F1 | 41.88 / 38.80 / 36.66 F1 | **42.41 / 39.60 / 34.88 F1 (`0` 膨胀, `1.86×–2.49×`)** |
| **Aider-TDD** (20 个 `unittest` 仓，最终 / 首轮通过) | `Qwen3-8B` / `Qwen3.5-9B` | 75/75% \| 85/50% | — | 65/60% \| 80/10% | 65/60% \| 85/10% | **75/75% (`1.90×`, 总耗时 `-23.9%`) \| 85/45% (`1.52×`, 总耗时 `-11.3%`)** |
| **Aider-SWE** (16 会话 79 轮整文件改写, EM) | `Qwen3-8B` / `Qwen3.5-9B` | 15.19% \| 16.46% | — | 13.92% \| 15.19% | 10.13% \| 15.19% | **13.92% (`0.87×`) \| 16.46% (`=Stock`, `1.17×`)** |
| **OpenHands-6S** (144 步滑动压缩, `Δ≈-1050`) | `Qwen3-8B` / `Qwen3.5-9B` | 79.86% \| 90.28% | 不适用（压缩） | 48.61% \| 51.39% | 22.92% \| 58.33% | **70.14% (`+47.2 vs Shift`, `1.92×`) \| 77.78% (`+26.4 vs SCR`, `1.50×`)** |

### 5.2 Hybrid `Qwen3.5-9B` 六基准 GDN 冷段算子对照（合计 492 题，`stride=64`）与 48 层 `Qwen3.6-27B`

| 基准（题数） | `gdn_frozen`（仅恢复 $\mathrm{Conv}_v^{\text{old}}$） | **`gdn_none`（双快照恢复，0 公式）** | `gdn_meanfield`（一阶迹衰减） | `none` 相对 `meanfield` TTFT 降幅 |
|---|---:|---:|---:|---:|
| **`M1+M2` 9B (40)** | 80.00% (`368.4ms`) | **80.00% (`417.2ms`)** | 80.00% (`480.6ms`) | `-13.19%` |
| **`CompAct-Bench stale` 9B (41)** | 95.12% (`398.0ms`) | **92.68% (`447.5ms`)** | 92.68% (`496.5ms`) | `-9.87%` |
| **`CrossCodeEval Python` 9B (100)** | 7.00% / **51.43 ES (`-6.59` 下降)** | **8.00% / 58.02 ES (`150.0ms`)** | 8.00% / 57.42 ES (`158.6ms`) | `-5.42%` |
| **`MAB Conflict mh_6k` 9B (100)** | 32.00% / 33.00 F1 | **34.00% / 34.33 F1 (`273.5ms`)** | 33.00% / 33.33 F1 (`304.6ms`) | `-10.21%` |
| **`LongMemEval MS` 9B (133)** | 27.82% / 30.13 F1 | **24.81% / 29.61 F1 (`884.6ms`)** | 24.06% / 29.08 F1 (`891.8ms`) | `-0.81%` |
| **`LongMemEval KU` 9B (78)** | 66.67% / 59.77 F1 | **66.67% / 58.29 F1 (`777.5ms`)** | 66.67% / 57.85 F1 (`817.8ms`) | `-4.93%` |
| **48 层 `Qwen3.6-27B` `M1+M2` ($H=1536$, 40)** | — (`SCR`: 42.50%, `310.3ms`) | **90.00% (`1327.6ms`, `2.50×`; $H=0$: 90.00%, `2.72×`)** | 87.50% (`1418.9ms`, `2.34×`) | `-6.43%` |

### 5.3 跨家族统一协议（$\rho=15\%$）、统一 GT 召回与 3,729 次配对公开显著性
- **统一 $\rho=15\%$ 单次编辑总表**：`Qwen3-8B` (A100) 三任务宏平均 EM **`58.01% > Stock 57.53%`** (`+0.48 pp`, 六任务加速 `1.60×–3.90×`; $\rho=10\%$ 时 `M1+M2` 达 `82.50% / 4.97×`)；`Qwen3.5-9B` (A100 `pinned_cpu`) 三任务宏平均 EM **`66.33%`** (挽回 `97.3%`, 加速 `1.24×–2.05×`, `SCR` `1.88×–6.47×`)；`Llama-3.1-8B` (A800 `pinned_cpu`) `M1+M2` `+50.0 pp` (`3.18×`)、`LME-MS` 双超 Stock (`21.05% / 18.57`, `1.81×`)。
- **统一 GT Hop 块审计与层数扫描 $L_s$**：在同一 `gt_hop_annotations.json` 口径下，`ZPA-K` 在 `8B / 9B` 上取得 **`100% M1 Hit≥1`** 与 **`58.6% / 64.4%` 全块召回**；`9B` 单中层 $L_s=1_{\text{mid}}$ 仅需 **`5.73 ms`** 即达 `80.0% = Stock`；完整报告 `Llama-3.1` $L_s=2$ (`35.0% M1 / 75.61% CB`) 与 $L_s=8$ (`25.0% M1 / 78.05% CB`) 的跨任务权衡。
- **3,729 次配对公开基准评测（`1,200 MAB + 1,029 LME [399 MS + 234 KU + 396 TR] + 1,500 CCE`，10,000 次逐评测与按唯一题目聚类 [`1,243` 道唯一题目] 蒙特卡洛符号翻转置换检验）**：`MAB` `54.08% > SCR 52.83%` (**`p_pool=0.0001, p_cluster=0.0002`**, 聚类 95% CI `[+0.58, +1.92] pp`，较 Append `27.33%` `+26.75 pp`；由于 400 题源自 4 个共享上下文分片、三模型净赢题数为 `+9/+4/+2/0`，按仅 4 个粗分片的 $2^4=16$ 穷举翻转敏感性检验为 `p_context=0.125`)；`LME` 全集 `31.97% > 31.10%` (`p_pool=0.0235, p_cluster=0.0585`, 聚类 95% CI `[-0.10, +1.94] pp`)、多会话 `24.56% > 22.06%` (**`p_pool=0.0034, p_cluster=0.0237`**, 聚类 95% CI `[+0.50, +5.01] pp`)；`CCE` `9.93% EM / 60.23 ES` (EditSim `60.23 vs 59.93`, `p_pool=0.0810, p_cluster=0.0677`, 聚类 95% CI `[-0.08, +0.69]` vs. SCR)；`Letta-8Turn` 按 40 个会话聚类检验对 `Append` / `SCR` / `Shift` 均为 **`p_cluster=0.0001`**。

### 5.4 Stage-2 / 2B / 2C 硬件级与逐请求留证全闭环验证（`results/stage2_audit_202/`、`stage2_audit_a800/`、`stage2b_closure_a800/`、`stage2c_closure_a800/`）
- **同目标提示词 `Stock+RadixCache` 低命中观测与 8 轮全链总墙钟（`T0 + sum(T1..T8)`）**：由于中段编辑紧随简短系统头 `P`（`~180–210` tokens）发生，`RadixCache`（按 $\sum\text{cached}/\sum\text{prompt}$ 固定分母）在 `Qwen3-8B` / `Llama-3.1-8B` 上仅复用前缀 `P`（平均 `181.4` / `209.3` tokens，即 `1.38%` / `1.66%`），在当前默认 SGLang 0.5.17 配置（`mamba_radix_cache=auto`）下的 `Qwen3.5-9B` 实测 `320/320` 轮命中为 `0` tokens（`0.00%`），其余 `~12K` 后缀必须逐轮全量重算；`AgentKV`（`256/pinned_cpu`）在 `Letta-8Turn`（`20×8=160` 轮）严格计入首轮捕获与全部 `save_as` 写盘的全链总耗时上实现 **`1.53×`（8B A100：`8.99s` vs `13.76s`，`82.50% = Stock+Radix`）**、**`1.38×`（9B A100：`9.64s` vs `13.29s`，`90.00%`）** 与 **`2.75×`（9B A800 异步 `non_blocking` DMA：`6.88s` vs `18.93s`，`90.00%`）** 净加速。
- **配对无冲突编辑 `cb_clean`（$n=72$）与 `Llama-3.1` $2\times 3$ 指定单元格对照（非可相乘独立效应）**：`cb_clean` 上默认 $\rho=15\%$ 取得 `90.28% (=Stock, 2.48×)`（8B）与 `95.83% (>Stock 94.44%, 1.95×)`（9B），显式零预算 $\rho=0\%$ 达 **`4.57×`（`276.6ms`）** 与 **`5.50×`（`210.7ms`）**；`left_ctx=16` 在 `Qwen3-8B` 上将 `M1+M2` EM 提升至 **`82.50% (=100% Stock @ 2.64×)`**；在 `Llama-3.1-8B`（20 道带 caller 标注的 $M1$ 题）的 $2\times 3$ 因子实验（`{L_s=8, L_s=2=[0,31]} × {lc ∈ {0,16,32}}`）中，相对 `(L_s=8, lc=0)` 固定 `L_s=8` 时 `lc: 0->32` 将 2-hop 调用方召回提升 **`7.5×`（`5.0% -> 37.5%`）**，固定 `lc=0` 时 `L_s: 8->2` 提升 **`3.0×`（`5.0% -> 15.0%`；`L_s=2` 下 `lc: 0->32` 升 `2.67×` 至 `40.0%`）**，联合对照 `(L_s=8, lc=0) -> (L_s=2, lc=32)` 将调用方召回提升 **`8.0×`（`5.0% -> 40.0%`）**、远端召回提升 **`4.3×`（`6.53% -> 28.27%`）**，`M1+M2` EM 由 **`62.50%` 升至 `70.00%`（`L8, lc=32`, `3.11×`）与 `72.50%`（`L2, lc=32`, `+60.0 pp` vs SCR @ `3.22×`）**。
- **统一生产协议（`stride=256, pinned_cpu, ZPA:k_batch`）A800 同机 GDN 四算子、链式差分 `save_as` 与二进制 GiB HBM 账单（$1\text{ GiB}=1024\text{ MiB}$）**：`gdn_frozen` 在 A100 与 A800 上均跌至 **`75.00%`（`-5.00 pp`）**；A800 同机四算子下 `gdn_scalar` 为 `80.00% / 90.24%`，`gdn_meanfield` 为 `80.00% / 92.68%`，**`gdn_none`** 达 **`80.00% / 92.68%` 且延迟低 `5.3%–8.5%`**；160 轮链式差分 `meanfield` 零报错达 `90.62%`，而 **`gdn_none`** 达 `90.00%` 且**全链快 `2.21×`（`2.75×` vs `1.24×`）**。插件常驻 GPU 侧存严格为 `gpu_kv_bytes=0, gpu_gdn_bytes=0`；约每秒轮询（`~0.83–0.85 Hz`）A800 原始 `nvidia-smi` CSV 与 A100 Stage-2 汇总采样显示服务端总 HBM：A800 Qwen3.5-9B `58.45 GiB` (`59,854 MiB`) vs `62.50 GiB` (`64,000 MiB`)，Llama-3.1-8B `57.95 GiB` (`59,340 MiB`) vs `62.59 GiB` (`64,088 MiB`)；A100 汇总快照 Qwen3.5-9B `29.79 GiB` (`30,510 MiB`) vs `31.75 / 33.75 GiB` (`32,514 / 34,564 MiB`)（A100 Qwen3-8B 单会话主机锁页 DRAM KV 为 `1,816.7 MiB = 1.77 GiB`）。
- **三组到达随机种子 16 会话开环泊松并发 QPS（合计 `2,160` 条请求，64 位 `sha256[:16]` 摘要溯源与双口径 SSE 披露）及双卡 `TP=2` 原始事件流分批验证**：主种子 `202600`（`5 档 × 60 = 300` 条/模式，共 `1,200` 条，64 位 `sha256[:16]` 摘要由确定性配方离线重建并与 `1,200/1,200` 条线上长度吻合）与两组重复种子 `202700, 202800`（`4 档 × 30 = 120` 条/种子/模式，共 `960` 条，HTTP 派发现场直接记录 64 位 `sha256[:16]` 摘要）单次运行内提示词 100% 唯一（跨独立重启运行时取模配方使 `202800` 与 `202600` 每模型共享 `64/240` 个目标摘要，到达间隔 RNG `seed_base+100λ` 在同 `λ` 下互异、跨不同 `λ` 档存在如 `202600@2.0` 与 `202700@1.0` 的重合）；`Stock+Radix` 至多仅复用简短共享前缀（Llama-3.1 为 `71.0/71` tok [`300/300`]；Qwen3.5-9B 平均 `45.45/54` tok [`0–48` tok，`0/300` 完整命中 `P`]），全量 **`0/2,160` 观测到整句重复命中（`0/2,160` 亚百毫秒请求）**；在配备双口径 SSE 计时的 `960` 条 Stage-2C 请求上（早期 `1,200` 条仅单口径），`960/960`（`100%`）首个生成事件即携带非空文本（未分别舍入前 `vis_minus_gen_ttft_ms` 两位小数全为 `0.00 ms`；先后两次取钟再按 1 位小数舍入后 `947/960` 条字段相等、`13/960` 条相差 `0.1 ms`）。测试负载档下最高实测完成吞吐：Hybrid `Qwen3.5-9B` 由 `0.84 -> 1.95 req/s`（**A800 主种子 `2.32×`；三种子均值 `0.86 -> 1.91 req/s = 2.23×`；A100 `2.11×`**），Dense `Llama-3.1-8B` 由 `0.89 -> 2.75 req/s`（**主种子 `3.09×`；三种子均值 `0.92 -> 2.81 req/s = 3.05×`**，三组种子在 $\lambda \le 2.0$ 全程 `100%` $\le 2\text{s}$ SLO）。在真实双卡 SGLang `--tp-size 2`（A800 GPUs `6,7`）部署中，已公开归档全部 8 份分 rank 原始逐事件流（`*.raw_events.jsonl`，SHA-256 与 `manifest.json` 完全一致并可字节级生成有序 `splice_spans`），在两批独立归档实验中均证实 **100.0% 跨卡 `hot_blocks` 与有序逐段 `splice_spans` 一致**：**（A）Stage-2B 单次/4 轮批（`170/170` 条评测 + `2/2` 条预热）** 中，`Llama-3.1-8B` 单次编辑为 `M1+M2 62.50%`（Stock `77.50%`，`2.27×`；与 `TP=1` EM 一致 `40/40`、热块相同 `37/40`、Jaccard `0.980`）与 **`CB 80.49%`（`= Stock 80.49%`，`2.35×`）**，`Qwen3.5-9B` 单次编辑为 `M1+M2 77.50%`（Stock `80.00%`，`1.69×`）与 **`CB 92.68%`（`> Stock 90.24%`，`1.78×`；与 `TP=1` 81 题 EM 一致 `80/81`、热块相同 `76/81`、Jaccard `0.985`）**；**（B）Stage-2C `5×4=20` 轮/模型逐步增量 $\Delta=(+48, -32, 0, +16)$ 链（`40/40` 条评测 + `2/2` 条预热）** 中，`Qwen3.5-9B` 达 **`85.0%` 总 EM / `100.0%`（`5/5`）末轮 EM**（经验对照 `TP=1`: `80.0%`，逐轮 EM 一致 `19/20`，逐段相同 `15/20`，Jaccard `0.927`），`Llama-3.1-8B` 达 `45.0%` 总 EM / `60.0%` 末轮 EM（`TP=1`: `40.0%`，逐轮 EM 一致 `19/20`，逐段相同 `18/20`，Jaccard `0.969`）。

### 5.5 Stage-3 同服务栈同质量稀疏重算对照与受控机理归因（`results/stage3_isoquality_a800/`）
- **分任务同质量延迟前沿（拒绝宏平均掩盖，A800 在线 SGLang 0.5.17，`pinned_cpu, stride=256`）**：在 Hybrid `Qwen3.5-9B` `M1+M2`（`Stock+Radix = 80.00%, 1,096.9 ms`）上，`Boundary+Recency` 在 $\rho=50\%$ 仍仅 `52.50%`（`-27.50 pp`），`Shallow-L0`（`CacheBlend-L1` 式首全注意力层选块）需扫至 `ρ=35%`（实际重算 `57.80%`，`845.8 ms, 1.30×`）方追平 `80.00%`，而 **`AgentKV-ZPA-K` 在 `ρ=15%`（实际 `25.71%`，`545.5 ms, 2.01×`）无损追平 `80.00%`（同质量 TTFT 低 `35.5%`、实际重算少 `2.25×`）**；在 Hybrid `Qwen3.5-9B` `CompAct-Bench` 上 `AgentKV@5%` 以 **`364.6 ms`（`3.17×`，实际 `10.36%`）达 `92.68%`（`+2.44 pp > Stock`）**；在 Dense `Llama-3.1-8B` `CompAct-Bench`（`Stock+Radix = 80.49%, 990.5 ms`）上，两稀疏基线在 `ρ=50%` 仍停在 `75.61%`（`-4.88 pp`），**`AgentKV@10%` 以 `252.2 ms`（`3.93×`，实际 `11.85%`）唯一进入 `-2.5 pp` 同质量带（`78.05%`）**并在 `ρ=50%`（`696.0 ms, 1.42×`）唯一追平 `80.49%`；在高度敏感的 `Llama-3.1-8B` `M1+M2`（`Stock+Radix = 77.50%`）上，`AgentKV (lc=32)` 在 `318.4 ms`（`3.18×`）达 `70.00%`（`M2=100%`）且在 `ρ=50%`（**`685.0 ms, 1.48×`**）唯一进入 `-2.5 pp` 同质量带（**`75.00%`**，两基线 `<= 62.50% / 67.50%`）；在含 `T0 + save_as` 的 8 轮 `Letta-8Turn` 上，仅 **`AgentKV@15%`** 同时在 9B（`90.00% vs 92.50%`, `7.65s vs 11.10s = 1.45×`；`@25%` `91.25% @ 1.23×`）与 Llama-3.1（`75.62% vs 78.12%`, `4.63s vs 9.74s = 2.10×`；`Shallow-L0` 跌至 `63.75%`）上守住 `ΔEM = -2.50 pp`。
- **正交 $2\times 2$ 零位移（$\Delta=0$ vs. $\Delta=+64$）与 181 题完全锁定热块计划 GDN 归因**：经 `2,440` 条逐请求位移核验，无关编辑 `Clean` 上 `SCR` 在 `Δ=0` 与 `+64` 均不低于 Stock（`7.76×/7.71×` 与 `7.39×/6.55×`），但在 **等长零位移（`Δ=0`，后缀位置零移动）** 的 `M1+M2` 上 `SCR` 依然暴跌 `-37.50 pp`（9B `42.50%`）与 `-65.00 pp`（Llama `12.50%`），而 **`AgentKV@15%` 恢复 `80.00% = Stock`（`2.48×` vs `Boundary 47.50% / Shallow-L0 72.50%`）与 `70.00%`（`3.26×` vs `Shallow-L0 57.50%`）**，证明内容依赖选择机理；在 Hybrid `Qwen3.5-9B` 181 题（`m1m2` 40 + `cb_stale` 41 + `cce_py100` 100）上锁定 `181/181` 逐字节相同的 `splice_spans`，**`locked_none` 较丢弃 $S_v^{\text{old}}$ 的 `locked_frozen` 在 `M1+M2` 提升 `+7.50 pp`（`80.00% vs 72.50%`，`M1` `+15.0 pp`）、在 `CCE` 提升 `+2.59` EditSim（`58.96 vs 56.37`）**，并持平/优于 `scalar`/`meanfield` 且快 `10.1%–11.4%`。

### 5.6 Stage-4 OpenAI `/v1/chat/completions` 自动会话（`AGENTKV_AUTO_SESSION=1`）、外部在线 CLM（`ClmAgent`）与构造 `LIVE_CTX_MAIN.txt` 协议镜像分列评测（`results/stage4_clm_live_a800/`）
- **零侵入自动会话机制与显存边界**：基于 C 数组 `memmem` 加速的 `infer_auto_session_edit`（~`1.0 ms` 完成 14K token LCP + 32-token 锚点多段匹配、逐 token 原始坐标 UnRoPE、读者租约不可变快照、与显式会话隔离及歧义并列保守回退）使外部 OpenAI `/v1/chat/completions` 客户端通过 Bearer 鉴权隔离开箱接入；全量 `78` 份溯源文件（含全部 `14` 份原始服务端事件流）严格核验 `1,419` 次 `session_saved` 事件的 **`gpu_kv_bytes=0, gpu_gdn_bytes=0`（常驻 GPU 侧存 `0.0 MB`）**、`330/330` 次全请求体 SHA-256 `full_req_sha16` 配对回放与 `36/36` 局 `harness == proxy == replay` 三方调用闭合，单张 80 GB A800 上 48 层 `Qwen3.6-27B` 闭环 AgentKV 总峰值 HBM 仅 `68.89 -> 70.77 GiB`（SCR `71.04 GiB`，对比 Shao et al. 2026 官方 SCR 需预留 **`21.97 GiB`** 静态 GPU 侧存缓冲）。
- **外部 `ClmStream`（`ClmAgent` + `LocalBashEnvironment`，核心源码未拷入本仓、运行时按 GPU 重定向独立工作目录与技能路径）官方 ContextBench 闭环与到达序配对轨迹回放（36 局闭环 + 36 局回放）**：48 层 `Qwen3.6-27B` 在 `needle-retention-K4-C8` 与 `sudoku-sketchpad-t8`（各 3 种子）上逐题完整追平 `Stock+Radix` 奖励（**`0.9792`** vs SCR `0.9583`，均 `51` 次调用），到达序配对轨迹回放（`45` 轮 post-$T_0$：`21` needle + `24` sudoku）相对总提示词及未命中 Stock 提示词（`cached_tokens=0`）预填充 token 削减 **`63.05%`（`171,732` vs `464,780`；`sudoku` 拼接 `83.9%`）**；`Qwen3.5-9B`（闭环 HBM `58.46 -> 61.32 GiB`）在 `needle-retention` 三模式全获 `1.000`（因 `sudoku-seed43` 8 次调用提前结束得 `0.125` vs Stock 12 次调用 `1.000`，总奖励 `0.8333` vs `0.9792`，总调用 `55` vs `59` 次，故不将较短局时宣称为同奖励加速），到达序配对回放（`53` 轮 post-$T_0$：`21` needle + `32` sudoku）预填充 token 削减 **`71.96%`（`195,055` vs `695,591`；`sudoku` 省 `86.6%`）**。由于 `ContextBench` 单轮仅 `4K–9K` tok 且每轮经 PCIe 同步写回全量 `pinned_cpu` `save_as` 快照，整体 post-$T_0$ 回放 P50 TTFT 未体现墙钟加速（9B：`603.9` vs `559.5 ms = 0.93×`，episode CI `[0.86, 1.12]×`，`sudoku` 为 `397.1` vs `415.1 ms = 1.05×`；27B：`1,249.6` vs `1,239.0 ms = 0.99×`，episode CI `[0.84, 1.13]×`，`sudoku` 为 `738.5` vs `806.5 ms = 1.09×`）。
- **独立构造 `12.3K–13.2K` Token `LIVE_CTX_MAIN.txt` 协议镜像评测（每模型 `80` 局 × `4` 模式 = `640` 条配对记录，含 Turn-1 `save_as` 写回）**：在 Type-A 冗余清理（$n=40$）上，`SCR (0%)` 与 **`AgentKV@15%`** 均无损保持 Stock 精度（9B `97.50%` @ `2.94×` / `1.32×`；27B `100.00%` @ `6.43×` / `2.05×`）；而在 Type-B `[[CTX_TURN]]` 工作笔记原地覆写（$n=40$）上，零修复 `SCR (0%)` 在 9B 暴跌 `-40.00 pp`（CI `[-55.0, -25.0]`）、在 27B 暴跌 `-50.00 pp`（CI `[-65.0, -35.0]`）至 `47.50%`，**`AgentKV@15%` 在 9B 无损恢复 `87.50% = Stock`（较 SCR `+40.00 pp`，`755.21 ms`，`1.65×`，CI `[1.51, 1.70]×`），在 27B 恢复 `92.50%`（较 SCR `+45.00 pp`，`1,377.89 ms`，`2.60×`，CI `[2.36, 2.73]×`；`ρ=25%` 达 `95.00%` [`ΔEM = -2.50 pp`]，`1,894.63 ms`，`1.89×`）**。
- **五档等预算真值 Hop-1 vs. Hop-2 多跳修复消融（`results/oracle_hop12_a800/`，90 项清单索引文件含原始服务端事件流、`1,440` 条事件匹配评测样本行 [原始插件流共 `1,626` 个 RID]、`480` 条 `100%/0%` 零交叉重算记录及 `120` 对等预算配对）**：在路径与索引均解耦的单向二跳函数链（`B1`: `Hop-2` 不含 `E` 的新/旧根配置键、根函数标识符及共享模块路径前缀）与双变量矩阵二跳链（`B2`）上，**只修 `Hop-1`（`0%–10%`）与等预算安慰剂 `Oracle-Hop1+Rand`（`0%–10%`，实际重算率 `22.87%/24.38%` 与 `18.07%/19.68%` 与同修精确对齐至 `0.00 pp` 且保持 `Hop-2` 重算 `0%`）同样完全失效**，只修 `Hop-2` 同样仅 `0%–10%`，**唯有 `Oracle-Hop1+Hop2` 同修较等预算安慰剂显著跃升**（27B `100.0% / 100.0%` 追平 Stock，`+100.0 / +95.0 pp`；9B `70.0% / 30.0%` vs Stock `80.0% / 35.0%`，`+70.0 / +20.0 pp`；Llama `30.0% / 40.0%` 追平 Stock，`+25.0 / +30.0 pp`）；且在线 **`AgentKV-ZPA-K@15%`** 在无根标识符重叠下自动召回 `Hop-2`（27B `lc=0` 达 `100.0% / 100.0%` @ `2.43× / 2.49×`，`B2` 较 `Shallow-L0` `+10.0 pp`、官方 `M1` `+30.0 pp`；9B `lc=0` 达 `70.0% / 30.0%` @ `2.10× / 2.16×`，`M1` `+15.0 pp`；Llama `B1 / B2 (lc=0) / M1 (lc=32)` 较 `Shallow-L0` 分别领先 `+15.0 / +10.0 / +15.0 pp`）。
