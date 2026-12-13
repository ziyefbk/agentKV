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
2. **二维切块（$c_s=2048, c_e=256$）逐 token 最大跨编辑余弦亲和**（单块 FP32 相似度内存恒 $\le 128\text{ MiB}$，纯插入置 $a^{\text{old}}\equiv 0$，纯删除置 $a^{\text{new}}\equiv 0$）：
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
- **3,729 次配对公开基准评测（`1,200 MAB + 1,029 LME [399 MS + 234 KU + 396 TR] + 1,500 CCE`，10,000 次逐评测与按题目聚类 [`1,243` 个独立题目] 蒙特卡洛符号翻转置换检验）**：`MAB` `54.08% > SCR 52.83%` (**`p_pool=0.0001, p_cluster=0.0002`**, 聚类 95% CI `[+0.58, +1.92] pp`，较 Append `27.33%` `+26.75 pp`)；`LME` 全集 `31.97% > 31.10%` (**`p_pool=0.0235, p_cluster=0.0585`**)、多会话 `24.56% > 22.06%` (**`p_pool=0.0034, p_cluster=0.0237`**, 聚类 95% CI `[+0.50, +5.01] pp`)；`CCE` `9.93% EM / 60.23 ES` (EditSim `60.23 vs 59.93`, `p_pool=0.0810, p_cluster=0.0677` vs. SCR)；`Letta-8Turn` 按 40 个会话聚类检验对 `Append` / `SCR` / `Shift` 均为 **`p_cluster=0.0001`**。

### 5.4 第二阶段与 Stage-2B 硬件级审计全闭环验证（`results/stage2_audit_202/`、`results/stage2_audit_a800/`、`results/stage2b_closure_a800/`）
- **同目标提示词 `Stock+RadixCache` 低命中机理与 8 轮全链总墙钟（`T0 + sum(T1..T8)`）**：由于中段编辑紧随简短系统头 `P`（`~180–210` tokens）发生，`RadixCache` 在 `Qwen3-8B` / `Llama-3.1-8B` 上仅能复用前缀 `P`（平均 `181` / `209` tokens，即 `1.4%–1.8%`），在 `Qwen3.5-9B`（SGLang `auto` Mamba Radix 策略禁用跨线性层分支前缀共享）上命中为 `0` tokens（`0.0%`），其余 `~12K` 后缀必须逐轮全量重算；`AgentKV`（`256/pinned_cpu`）在 `Letta-8Turn`（`20×8=160` 轮）严格计入首轮捕获与全部 `save_as` 写盘的全链总耗时上实现 **`1.53×`（8B A100：`8.99s` vs `13.76s`，`82.50% = Stock+Radix`）**、**`1.38×`（9B A100：`9.64s` vs `13.29s`，`90.00%`）** 与 **`2.75×`（9B A800 异步 `non_blocking` DMA：`6.88s` vs `18.93s`，`90.00%`）** 净加速。
- **配对无冲突编辑 `cb_clean`（$n=72$）与 `left_ctx × L_s` 双架构受控因果干预**：`cb_clean` 上默认 $\rho=15\%$ 取得 `90.28% (=Stock, 2.48×)`（8B）与 `95.83% (>Stock 94.44%, 1.95×)`（9B），显式零预算 $\rho=0\%$ 达 **`4.57×`（`276.6ms`）** 与 **`5.50×`（`210.7ms`）**（因长后缀共享语法标点的全局极值 $\max\delta \in [0.15, 0.28] > 0.035$，不宣称标量阈值自动门控）；`left_ctx=16` 在 `Qwen3-8B` 上将 `M1` 2-hop 调用方召回由 `55.0% -> 60.0%`、`M1+M2` EM 由 **`80.00% -> 82.50% (=100% Stock @ 2.64×)`**；在无 QK-Norm 的 `Llama-3.1-8B` 上，$2\times 3$ 因子实验（`{L_s=8, L_s=2=[0,31]} × {left_ctx ∈ {0,16,32}}`）将 `M1` 2-hop 调用方召回提升 **8.0 倍（`5.0% -> 40.0%`）**、远距召回提升 **4.3 倍（`6.53% -> 28.27%`）**，`M1+M2` EM 由 **`62.50%` 升至 `70.00%`（`L8, lc=32`, `3.11×`）与 `72.50%`（`L2, lc=32`, `+60.0 pp` vs SCR @ `3.22×`）**。
- **统一生产协议（`stride=256, pinned_cpu, ZPA:k_batch`）A800 同机 GDN 四算子与 8 轮链式差分 `save_as`**：`gdn_frozen` 在 A100 与 A800 上均跌至 **`75.00%`（`-5.00 pp`）**；A800 同机四算子对照下 `gdn_scalar` 为 `80.00% / 90.24%`（`479.5 / 505.9ms`），`gdn_meanfield` 为 `80.00% / 92.68%`（`476.2 / 508.8ms`），**`gdn_none`** 取得 **`80.00% / 92.68%` 且延迟更低（`451.0 / 465.5ms`，快 `5.3%–8.5%`）**。连续 8 轮链式差分 `meanfield`（`LayerHistory.migrate_cold_span`，160 轮）零报错达 `90.62%`（`1,720.5ms`，全链 `1.24×`），而 **`gdn_none`** 达 `90.00%`（`T8=100%`），**单轮快 `2.94×`（`584.4ms`）、全链快 `2.21×`（`2.75×` vs `1.24×`）**。
- **逐请求唯一中段编辑 16 会话开环泊松并发 QPS（每速率 `N=60 × 5 = 300` 请求/模式，含派发前排队，附 1Hz 原始 `nvidia_smi_timeseries.csv`）与真实双卡 `TP=2` 部署验证**：消除静态重复 Turn-1 提示词假性整串缓存命中后，A800 全部 `1,200` 条开环请求 **`<100 ms` 异常样本为 `0/1,200`**（`Stock+Radix` 最小 TTFT `823–891 ms`，每档 `60/60` 完整生成 $\ge 16$ tokens）：在 Hybrid `Qwen3.5-9B` 上开环容量由 `0.84` 升至 **`1.95 req/s`（A800 `2.32×`；A100 为 `0.74 -> 1.56 req/s`, `2.11×`）**，$\lambda=1.0$ 下 $\le 2\text{s}$ SLO 由 `6.7%` 升至 **`100.0%`**、P50/P99 降低 **`13.5× / 11.8×`（`8,669.7 -> 642.3 ms`）**；在 32 层 Dense `Llama-3.1-8B` 上异步 `non_blocking` H2D 拷贝将开环容量由 `0.89` 升至 **`2.75 req/s`（`3.09×`）**，在 $\lambda \in \{0.5, 1.0, 2.0\}$ 全程维持 **`100.0%` $\le 2\text{s}$ SLO**（$\lambda=1.0$ P50 降低 **`17.0×`，`6,887.8 -> 405.5 ms`**；$\lambda=2.0$ P50 降低 **`30.8×`，`13,191.8 -> 428.2 ms`**），常驻 GPU 侧存严格为 `gpu_kv_bytes=0, gpu_gdn_bytes=0`。在真实双卡 SGLang `--tp-size 2`（A800 GPUs `6,7`）部署中，跨卡 NCCL/Gloo 归约在 `Llama-3.1-8B`（`62.50% / 80.49% = Stock`, `2.27× / 2.35×`）与 `Qwen3.5-9B`（`77.50% / 92.68% > Stock`, `1.69× / 1.78×`，4 轮 `+48/-32/0/+16` 变长位移链 `100%` EM）全部 **`172/172`（`86/86 + 86/86 = 100.0%`）条双 rank 独立日志上实现路由计划与拼接跨度逐字节 100% 一致**。
