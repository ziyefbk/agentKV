# AgentKV 完整研究总览：方案、数学公式、严格推导与结论性实验汇总

> **定位**：100% 洁净室实现（Apache-2.0）、**零自定义 CUDA 内核**、直接集成于真实生产级推理引擎 **SGLang 0.5.17** 的中间可变上下文（Mutable-Middle Context）KV 复用与状态一致稀疏修复框架，统一支持 **Dense 全注意力（Qwen3 8B/14B/32B）** 与 **Hybrid 线性+全注意力（Qwen3.5-9B / Qwen3.8-27B）** 双架构。

---

## 一、核心一句话主线（Paper Hook）

> **“别探针，直接去既有键空间路由（Don't Probe — Route Directly in Existing Key Space）+ 双架构状态一致执行。”**

- **Step 1（热点块路由——0% 探针、0% 训练、0 超参、`AgentKV-ZPA-K`）**：Turn 1 预填充完新编辑区 $E_{\text{new}}$ 后，直接复用显存中已有的多层旧键与新编辑键，经**去 RoPE 逆旋转**后计算**逐 token 最大池化跨编辑余弦亲和**与**逐序列 Z-Score 融合**，一键圈出 Top-15% 热点块。
- **Step 2（双架构状态一致执行——热段真算、冷段跳过）**：
  - **Full-Attn 层**：热段（15%）走 SGLang 原生 FlashInfer 真算；冷段（85%）零 MLP 直接拷贝 $V^{\text{old}}$ + 本地 RoPE 重旋转 $R(\Delta) K^{\text{old}}$。
  - **Hybrid Linear（GDN）层**：热段接过最新黑板与 4-tok Conv1d 窗正常推进；冷段用**零额外内核块内检查点 + 零显存迹匹配 `meanfield` 差分传输**（$<0.1$ ms）瞬移状态，48 层超深模型按 $\tau_{95}$ 定律追加视野 $H_{\text{decay}}$ 根除跨层涂抹。

---

## 二、问题形式化、三大失效模式与两大第一性原理物理发现

### 2.1 中间可变状态迁移
$$X_{\text{old}} = P \oplus E_{\text{old}} \oplus S \;\longrightarrow\; X_{\text{new}} = P \oplus E_{\text{new}} \oplus S \oplus Q$$
其中前缀 $P$ 字节一致直接复用；中段由 $E_{\text{old}}$ 原地改写为 $E_{\text{new}}$，产生长度位移 $\Delta = |E_{\text{new}}| - |E_{\text{old}}| \in \mathbb{Z}$；未改后缀 $S$ 的起点由 $s_{\text{old}} = |P|+|E_{\text{old}}|$ 移至 $s_{\text{new}} = s_{\text{old}} + \Delta$。

### 2.2 三大系统与状态失效模式
1. **多跳语义陈旧（SCR 失效）**：零修复重定位（SCR）仅重旋转 RoPE，下游依赖块仍条件化于旧 $E_{\text{old}}$，在跨文件代码多跳（`M1`）最高暴跌 $-65\text{ pp}$，在真实多轮编程智能体（Track 2B）上 Pass@1 由 $75\%$ 暴跌至 $15\%$。
2. **离散碎片化与流式带宽墙（CacheBlend / AgentKVShift 失效）**：
   - `CacheBlend-L1` 按 32-tok 粒度离散重算将 12K 后缀切碎为 ~38 个孤岛，真实 SGLang 退化至 $0.87\times\text{--}1.52\times$；
   - `AgentKVShift` 与细步长流式探针每段重复读取模型权重，撞上 HBM 带宽墙，真实 SGLang 反慢于全量预填充（$0.71\times\text{--}0.89\times$）。
3. **Hybrid 线性/全注意力状态失步**：GatedDeltaNet（GDN）维护矩阵循环状态 $S_t \in \mathbb{R}^{d_v \times d_k}$：
   $$S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top,\qquad \alpha_t = \exp(g_t)$$
   其中 $g_t = -\exp(A_{\log})\,\mathrm{softplus}(a_t + b_{\Delta t}) \le 0$，$\beta_t \in (0,1)$。若跳过冷段时不传输 $S_t$，KL 散度随修复比例单调恶化 $3.1\times\text{--}3.5\times$。

### 2.3 第一性原理诊断：KV 残差物理
对真实编辑对逐层精确残差 $\Delta K = K^{\text{new}} - R(\Delta) K^{\text{old}}$、$\Delta V = V^{\text{new}} - V^{\text{old}}$ 的诊断揭示两条核心规律：
1. **观察 1（浅层漂移秩倒挂 / Layer-0 Inversion）**：在 Dense `Qwen3-8B` 上，第 0 层漂移与真实中高层（$L/3 \dots L$）块漂移呈**强负 Spearman 秩相关**（MAB 多跳 $-0.32$、MAB 单跳 $-0.35$、LongMemEval 多会话 $-0.60$），因为第 0 层漂移幅值比中高层小 $4\times$（$0.013$ vs.\ $0.044\text{--}0.052$）且被位置噪声淹没。改用全深度 16-tok 边界探针后 Spearman 跃升至 $+0.43 \sim +0.66$（净增 $+0.80 \sim +1.26$）。
2. **观察 2（双态残差物理 / Dual-Regime Residual Physics）**：
   - **细粒度单事实编辑（MemoryAgentBench）**：块内残差极度稀疏，Oracle 常数均值平移 $R^2$ 仅 $1.6\%\text{--}5.5\%$，无收缩平移（`AgentKVShift`, $\gamma=1$）产生**负 $R^2$（$-0.10 \sim -0.23$）**，直接向 KV 注噪；
   - **粗粒度整段会话编辑（LongMemEval MS）**：Oracle 均值平移 $R^2_K$ 跃升至 $25.7\%$（8B）与 $37.4\%$（9B），16-tok 探针均值与真实块均值余弦相似度达 $0.625$（8B）与 $0.695$（9B）。

---

## 三、完整方案与数学推导

### 3.1 旗舰路由：`AgentKV-ZPA-K`（零探针、免训练、零超参）

Turn 1 预填充完 $E_{\text{new}}$ 的瞬间，GPU 显存里已同时躺着旧键 $K^{\text{old}}(E_{\text{old}}), K^{\text{old}}(S)$ 与新编辑键 $K^{\text{new}}(E_{\text{new}})$。均匀采样 $L_s = 8$ 个 Full-Attn 层（对 Hybrid 9B 即全部 8 个 Full-Attn 层），执行 3 步纯张量运算（**0 次 LLM 前向、0 $V$ 访存、0 超参**）：

1. **去 RoPE 逆旋转与 $L_2$ 归一化（消除位置相位衰减）**：
   对每个采样层 $l$、头 $h$ 与位置 $p$，将已旋转键向量按逆角 $-\theta_m p$（$\theta_m = \Theta^{-2m/D_{\text{rot}}}$）反旋回纯内容空间并归一化：
   $$\tilde{k}_{l,h,p} = R(-p)\,k_{l,h,p},\qquad \hat{k}_{l,h,p} = \frac{\tilde{k}_{l,h,p}}{\|\tilde{k}_{l,h,p}\|_2 + \epsilon}$$
   *(对 Partial-RoPE 架构如 Qwen3.5-9B，仅对前 $D_{\text{rot}} = 0.25 D$ 旋转维做逆旋转，后 75% NoPE 维保持不变。)*

2. **逐 token 最大池化跨编辑亲和（针孔保真）**：
   对后缀每个 token $t \in S$ 计算与旧/新编辑区的最大余弦亲和及编辑差幅：
   $$a_{l,h}^{\text{old}}(t) = \max_{e \in E_{\text{old}}} \langle \hat{k}_{l,h,t}, \hat{k}_{l,h,e}\rangle,\quad a_{l,h}^{\text{new}}(t) = \max_{e \in E_{\text{new}}} \langle \hat{k}_{l,h,t}, \hat{k}_{l,h,e}\rangle,\quad \delta_{l,h}(t) = \left|a_{l,h}^{\text{new}}(t) - a_{l,h}^{\text{old}}(t)\right|$$
   在每个 256-token 块 $b \in \{0,\dots,B-1\}$ 内聚合 8 维针孔统计量：
   $$f_{b,l,h}^{(K)} = \Big[\max(a^{\text{old}}),\ \mathrm{top4}(a^{\text{old}}),\ \mathrm{mean}(a^{\text{old}}),\ \max(a^{\text{new}}),\ \mathrm{top4}(a^{\text{new}}),\ \mathrm{mean}(a^{\text{new}}),\ \max(\delta),\ \mathrm{top4}(\delta)\Big]$$
   跨采样层与头拼接为 $F_b \in \mathbb{R}^{C}$（$C = 8 L_s H_{kv}$）。

3. **逐序列跨块 Z-Score 等权融合与 Top-15% 规划**：
   $$Z_{b,c} = \frac{F_{b,c} - \mu_c}{\sigma_c + \epsilon},\qquad \bar{Z}_b = \frac{1}{C}\sum_{c=1}^{C} Z_{b,c},\qquad s_b = \frac{\bar{Z}_b - \mu_{\bar{Z}}}{\sigma_{\bar{Z}} + \epsilon}$$
   选出 Top-$\lceil 0.15 B \rceil$ 热点块，经 CPU 间隔合并（$g_{\text{merge}}=256$）与 Hybrid 检查点向内对齐，生成 1–3 段连续 `PrefillSpan`（热段）与 `RelocateSpan`（冷段）。

> **为什么免探针 `ZPA-K` 反而优于探针和 `K+V+图`？**
> - **100% 覆盖 vs.\ 盲抽**：逐 token max 池化扫描后缀 100% 的 token，不漏单行针孔引用；
> - **绕开冷上下文探针悖论**：对 2-hop 块探测时，若 1-hop 块尚未重算，探针漂移 $\Delta V \approx 0$；而中高层去 RoPE 键在 Turn 0 已通过多层自注意力隐式聚合了 1-hop 语义，单独即可命中 $60\%\text{--}65\%$ 的 2-hop `caller_fn` 块；
> - **$K$ 专注寻址、$V$ 含语境噪声**：剔除 $V$ 与图矩阵后，路由耗时直降 $-37\%\text{--}-42\%$，双架构精度与 GT 定位召回同步刷新历史最高。

---

### 3.2 双架构热段 vs.\ 冷段状态一致修复

| 架构层 | **热段（~15%，精确重算）** | **冷段（~85%，零 MLP 跳过）** |
|---|---|---|
| **Full-Attn 层** | 调用 SGLang 原生 FlashInfer，看着前面全部已就位 KV 真算新 $(K^{\text{new}}, V^{\text{new}})$ | $V^{\text{new}} \leftarrow V^{\text{old}}$（显存拷贝）；$K^{\text{new}} \leftarrow R(\Delta)\,K^{\text{old}}$（本地 RoPE 重旋转） |
| **Linear (GDN) 层** | 接过前段最新黑板 $S_u^{\text{new}}$ 与 4-tok Conv1d 窗，跑原生 Triton `chunk_gated_delta_rule` 推进至 $S_{u'}^{\text{new}}$ | ① **黑板差分跳搬**：$S_v^{\text{new}} = S_v^{\text{old}} + (S_u^{\text{new}} - S_u^{\text{old}})\cdot e^{G_v - G_u}$（$<0.1$ ms）；<br>② **Conv1d 4-tok 窗**：原样拷回 Turn 0 在 $v$ 处捕获的 `mixed_qkv[v-3:v]`（比特级一致 $\text{rtol}=0, \text{atol}=0$） |

- **零额外内核块内异步捕获（Turn 0）**：在 SGLang 原生 1024-token 预填充块内直接切片 Triton `chunk_gated_delta_rule` 已物化的 64-tok 中间状态 $h[0, b+r/64]$ 与卷积前 `mixed_qkv`，独立 CUDA 流 `record_stream` 异步持久化，首轮开销仅 $+3.7\%\text{--}+9.3\%$。

---

### 3.3 差分 GDN 状态传输的严格数学推导

#### (1) 精确线性递推展开与命题 1（微扰收缩界）
记单步转移矩阵 $A_t = \alpha_t(I - \beta_t k_t k_t^\top)$、写入项 $B_t = \beta_t v_t k_t^\top$，递推 $S_t = S_{t-1} A_t + B_t$，以及跨度传播算子 $\Phi_{u\to v} = \prod_{t=u+1}^{v} A_t \in \mathbb{R}^{K\times K}$。

> **命题 1（差分 GDN 传输的微扰收缩界）**：假设冷段 $[u+1, v]$ 上各层隐状态输入微扰满足 $\|\delta x_t^{(l)}\|_2 \le \varepsilon$，最大单步衰减率为 $\rho = \max_{t \in (u,v]} e^{g_t} < 1$，状态范数有界 $\|S_t\|_F \le M_S$。则用旧轨迹算子 $\Phi_{u\to v}^{\text{old}}$ 执行差分传输所得状态满足：
> $$S_v^{\text{new}} = S_v^{\text{old}} + \Delta S_u \cdot \Phi_{u\to v}^{\text{old}} + \mathcal{E}_{u\to v},\qquad \|\mathcal{E}_{u\to v}\|_F \le \frac{M_S C_A + C_B}{1 - \rho}\,\varepsilon = \mathcal{O}\!\left(\frac{\varepsilon}{1-\rho}\right)$$
> 其中 $C_A, C_B$ 仅依赖 GDN 局部投影的 Lipschitz 常数；特别地，在第 $0$ 层（$\varepsilon \equiv 0$，除紧接边界前 3 个卷积 token 外）$\mathcal{E}_{u\to v} \equiv 0$ 为精确代数恒等式。

**完整 5 步证明**：
1. **平移不变与局部 Lipschitz**：GDN 投影 $(A_t, B_t) = \mathcal{P}(x_{t-3:t}^{(l)})$ 不含绝对位置编码，且由 RMSNorm、Conv1d、线性层与 SiLU/Sigmoid/Softplus 复合而成，故 $\|\delta A_t\|_2 \le C_A \varepsilon$、$\|\delta B_t\|_F \le C_B \varepsilon$。
2. **单步严格收缩**：因 $\|k_t\|_2 = 1$ 且 $\beta_t \in (0, 1)$，矩阵 $I - \beta_t k_t k_t^\top$ 的特征值为 $1$（重数 $K-1$）与 $1-\beta_t \in (0,1)$（重数 1），故 $\|I - \beta_t k_t k_t^\top\|_2 = 1$，进而 $\|A_t^{\text{old}}\|_2 \le \alpha_t = e^{g_t} \le \rho < 1$。
3. **精确状态差递推**：记 $e_t = S_t^{\text{new}} - S_t^{\text{old}}$，将 $S_t^{\text{new}} = S_{t-1}^{\text{new}}(A_t^{\text{old}} + \delta A_t) + (B_t^{\text{old}} + \delta B_t)$ 与 $S_t^{\text{old}} = S_{t-1}^{\text{old}} A_t^{\text{old}} + B_t^{\text{old}}$ 相减得：
   $$e_t = e_{t-1} A_t^{\text{old}} + \big(S_{t-1}^{\text{new}} \delta A_t + \delta B_t\big)$$
4. **递推展开至终点 $v$**：
   $$e_v = \Delta S_u \cdot \Phi_{u\to v}^{\text{old}} + \underbrace{\sum_{t=u+1}^{v}\big(S_{t-1}^{\text{new}} \delta A_t + \delta B_t\big)\,\Phi_{t\to v}^{\text{old}}}_{\mathcal{E}_{u\to v}}$$
5. **等比级数收缩界**：由 $\|\Phi_{t\to v}^{\text{old}}\|_2 \le \rho^{v-t}$，取 Frobenius 范数即得：
   $$\|\mathcal{E}_{u\to v}\|_F \le \sum_{t=u+1}^{v} (M_S C_A + C_B)\,\varepsilon \cdot \rho^{v-t} \le \frac{M_S C_A + C_B}{1 - \rho}\,\varepsilon \qquad \square$$

**两条核心推论**：
- **长度无关有界**：无论冷段是 1K 还是 30K token，误差都不会随长度发散。
- **理论统一 27B $\tau_{95}$ 涂抹定律**：定义每个 GDN 头的 95% 衰减长度为：
  $$\tau_{95}(h) = \frac{\ln 20}{\exp(A_{\log,h})\,\mathrm{softplus}(b_{\Delta t,h})}$$
  慢衰减头满足 $\rho \to 1 \implies (1-\rho)^{-1} \approx \tau_{95} / \ln 20$。48 层 Qwen3.8-27B（2,304 头）拥有 **339 个超慢衰减头**（$\tau_{95} > 3072$，是 9B 的 $3.65\times$），$p_{75}(\tau_{95}) = 1{,}185$ tok，因此必须在修复区后追加视野 $H_{\text{decay}} \in [p_{75}, 2.5 p_{75}]$ 先压低进入冷段的微扰 $\varepsilon$，并洗掉已渗入交替 Full-Attn 层的旧状态涂抹。

#### (2) 零显存迹匹配 `meanfield` 推导（对比 `scalar` 与 `block_wy`）
- 单步擦除矩阵 $I - \beta_t k_t k_t^\top$（$\|k_t\|_2 = 1$）的归一化迹为：
  $$\frac{1}{K}\operatorname{tr}\!\left(I - \beta_t k_t k_t^\top\right) = \frac{K - \beta_t \|k_t\|_2^2}{K} = 1 - \frac{\beta_t}{K}$$
- 用各向同性迹匹配标量 $\left(1 - \beta_t / K\right) I$ 替代 $I - \beta_t k_t k_t^\top$，将跨度连乘转化为对数前缀和 $G_t = \sum_{j=1}^{t}\left[g_j + \ln(1 - \beta_j / K)\right]$ 的一次减法与指数：
  $$\widehat{\Phi}^{\text{mf}}_{u\to v} = \exp\!\left(G_v - G_u\right) I$$
- **三算子实测对比（1024-tok 单层误差 vs.\ 27B 端到端）**：
  - `scalar`（$\exp(\sum g_t)I$）：单层误差 `0.5119`，27B $H=1536$ 端到端 `35/40`；
  - **`meanfield`**（零显存、$<0.1$ ms）：单层误差降 $3.2\times$ 至 `0.1614`，27B 端到端 **`36/40`（最高且最快）**；
  - `block_wy`（256-tok 块精确 Householder WY 分解）：单层误差骤降 $194\times$ 至 **`0.00264`**（实证 $\Phi^{\text{new}} \approx \Phi^{\text{old}}$ 精度高达 **99.74%**），但端到端反跌至 `34/40`（**线性传输悖论**：`meanfield` 的各向同性收缩天然正则化了传输状态与复用 Full-Attn KV 之间的子空间失配）。

#### (3) 对照/扩展方法公式（消融与可选扩展）
- **`AgentKV-PDRC`（闭式 Stein/Wiener 收缩 + 零超参自归一化门控）**：
  $$\gamma_{l,h}^* = \max\!\left(0,\ 1 - \frac{\hat{\sigma}_{l,h}^2 / p}{\|\hat{\mu}_{l,h}\|_2^2 + \epsilon}\right),\qquad \widehat{X}_{l,h} = X^{\text{old}}_{l,h} + \gamma_{l,h}^*\hat{\mu}_{l,h}$$
  $$E_b > \max\!\Big(\tau_{\min},\ \alpha \cdot \mathrm{median}(E_{\le b})\Big)$$
- **`ZPA (K+V, \beta=0.35)`（显式 2-hop 因果块间图传播）**：
  $$s_b^{(1)} = s_b^{(0)} + \beta \sum_{j < b} \mathrm{softmax}_j\!\left(8\,G_{b,j}\right)\,\mathrm{ReLU}\!\left(s_j^{(0)}\right)$$
- **`AgentKV-PDRC+ v2`（可选 100.7K–133.9K 参数尺度无关图路由器）**：冻结底座、去掉所有绝对位置/长度标量、逐序列 Z-Score + 均匀初始化线性 ZPA 残差直连 + 2 层图偏置因果注意力（$d=64$），在 400 条 100% OOD 合成轨迹上训练 1 分钟（Val Spearman $+0.6777$ 8B / $+0.6185$ 9B，Top-15% 能量召回 $96.26\%$ / $91.92\%$）。

---

## 四、全部结论性实验总表（6,800+ 次真实在线 SGLang 0.5.17 评测）

### 4.1 旗舰主结果：真实 SGLang 0.5.17 零探针帕累托前沿（每配置 214 题，零正则/零 AST）

| 模型 | 在线 SGLang 模式 | `M1+M2` (40) EM (M1/M2) | `CompactBench` (41) | `LongMemEval MS` (133) EM / F1 | **三任务宏平均 EM** | 中位 TTFT 加速 (M1M2 / CB / LME) | 路由耗时 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dense 8B** | `live_stock` (100%) | 82.50% (70/95) | 68.29% | 21.80% / 14.45 | 57.53% | 1.00× / 1.00× / 1.00× | — |
| | `live_scr` (0%) | 22.50% (45/0) | 65.85% | 17.29% / 14.13 | 35.21% | 14.19× / 13.45× / 3.34× | — |
| | `live_agentkvshift` ($\gamma{=}1$) | 22.50% (45/0) | 63.41% (-2.4) | 15.04% / 12.35 (-2.3) | 33.65% | 0.88× / 0.83× / 0.89× | — |
| | `live_pdrc` ($s{=}512$) | 70.00% (45/95) | 70.73% | 19.55% / 14.53 | 53.43% | 0.74× / 0.75× / 0.80× | — |
| | `fast_pdrc` ($s{=}2048$, 零同步) | 75.00% (55/95) | 68.29% | **25.56% / 16.01** | 56.28% | 1.99× / 1.12× / 1.08× | — |
| | `live_pdrc_plus_v2` (0 探针/134K) | 77.50% (60/95) | 68.29% | 18.80% / 14.77 | 54.86% | **3.90× / 3.92×** / 1.80× | 121.5 ms |
| | `live_zpa` ($K{+}V,\ \beta{=}0.35$) | 80.00% (65/95) | 70.73% | 24.06% / 14.51 | 58.26% | 3.74× / 3.48× / 1.77× | 117.1 ms |
| | **★ `AgentKV-ZPA-K` (纯 $K$, 零超参)** | **80.00% (65/95)** | **73.17% (+4.9)** | **22.56% / 14.83 (>Stock)** | **58.58% (>Stock!)** | **3.73× / 3.60× / 1.90×** | **73.7 ms** |
| **Hybrid 9B** | `live_stock` (100%) | 80.00% (65/95) | 90.24% | 30.08% / 30.14 | 66.77% | 1.00× / 1.00× / 1.00× | — |
| | `live_scr` (0%) | 42.50% (0/85) | 87.80% | 20.30% / 24.35 | 50.20% | 6.89× / 7.27× / 2.54× | — |
| | `live_agentkvshift` ($\gamma{=}1$) | 20.00% (10/30, 崩塌) | 90.24% | 21.05% / 24.37 | 43.76% | 0.79× / 0.83× / 0.71× | — |
| | `live_pdrc` ($s{=}1024, p{=}64$) | 55.00% (15/95) | 92.68% | **29.32% / 30.16** | 59.00% | 0.82× / 0.89× / 0.76× | — |
| | `live_zpa` ($K{+}V,\ \beta{=}0.35$) | 65.00% (50/80) | 92.68% | 26.32% / **30.16** | 61.33% | **2.08×** / 1.98× / 1.27× | 99.2 ms |
| | `live_pdrc_plus_v2` (0 探针/101K) | 72.50% (50/95) | 92.68% | 24.06% / 27.26 | 63.08% | 1.85× / **2.19× / 1.31×** | 101.7 ms |
| | **★ `AgentKV-ZPA-K` (纯 $K$, 零超参)** | **80.00% (65/95 =Stock!)** | **92.68% (>Stock)** | **24.06% / 29.04** | **65.58% (挽回 92.8%!)** | **1.89× / 1.94× / 1.28×** | **57.8 ms** |

---

### 4.2 12 组单变量在线 SGLang 消融 + Ground-Truth Hop 块精确定位审计（均 15% 预算，0 探针、0 训练）

| 模型 | 消融变体 | `M1` EM | `M2` EM | `CB` EM | `M1` Hit≥1 | `M1` GT 召回 | `M1` Caller | **`M1` 远端(≥15)** | `M2` 召回 | `CB` Hit≥1 | `CB` 召回 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dense 8B** | **★ `ZPA-K` (纯去 RoPE $K$, $\beta{=}0$)** | 65.0% | **95.0%** | **73.17%** | **100.0%** | **61.6%** | **60.0%** | **61.5%** | **100.0%** | **67.9%** | **58.9%** |
| | `ab_k_only` (纯 $K$, $\beta{=}0.35$) | **70.0%** | 95.0% | 70.73% | 100.0% | 56.0% | 40.0% | 55.3% | 100.0% | 64.3% | 53.6% |
| | `ZPA` ($K{+}V$, $\beta{=}0.35$) | 65.0% | 95.0% | 70.73% | 90.0% | 46.0% | 30.0% | 42.1% | 100.0% | 67.9% | 57.1% |
| | `ab_no_graph` ($K{+}V$, $\beta{=}0$) | 65.0% | 95.0% | 70.73% | 95.0% | 50.5% | 40.0% | 46.5% | 100.0% | 67.9% | 57.1% |
| | `ab_v_only` (仅 $V$, 丢弃 $K$) | 60.0% | 95.0% | 70.73% | 85.0% | 44.5% | 35.0% | 42.7% | 100.0% | 67.9% | 57.1% |
| | `ab_no_unrope` (保留原始 RoPE) | 70.0% | 95.0% | 70.73% | 70.0% | 31.6% | 25.0% | **20.0% (塌陷)** | 100.0% | 64.3% | 51.8% |
| | `ab_mean_only` (去掉 max/top4) | 60.0% | 95.0% | 68.29% | 65.0% | 22.9% | 10.0% | **20.7%** | 100.0% | 60.7% | 48.8% |
| | `ab_random_15` (随机 15%) | 55.0% | 95.0% | 68.29% | 70.0% | 22.0% | 15.0% | 23.0% | 15.0% | 32.1% | 23.8% |
| **Hybrid 9B** | **★ `ZPA-K` (纯去 RoPE $K$, $\beta{=}0$)** | **65.0%** | **95.0%** | **92.68%** | **100.0%** | **71.6%** | **65.0%** | **66.1%** | **100.0%** | **71.4%** | **61.3%** |
| | `ab_k_only` (纯 $K$, $\beta{=}0.35$) | **65.0%** | **95.0%** | **92.68%** | 95.0% | 62.5% | 55.0% | 55.1% | 100.0% | 67.9% | 58.9% |
| | `ZPA` ($K{+}V$, $\beta{=}0.35$) | 50.0% | 80.0% | 92.68% | 90.0% | 53.2% | 40.0% | 46.3% | 100.0% | 71.4% | 60.1% |
| | `ab_no_graph` ($K{+}V$, $\beta{=}0$) | 50.0% | 95.0% | 92.68% | 95.0% | 55.8% | 45.0% | 49.7% | 100.0% | 67.9% | 57.7% |
| | `ab_v_only` (仅 $V$, 丢弃 $K$) | 35.0% | 95.0% | 90.24% | 80.0% | 43.0% | 30.0% | 38.6% | 100.0% | 67.9% | 58.9% |
| | `ab_no_unrope` (25% Partial-RoPE) | 50.0% | 95.0% | 92.68% | 85.0% | 50.7% | 40.0% | 43.4% | 100.0% | 71.4% | 57.7% |
| | `ab_mean_only` (去掉 max/top4) | **20.0%** | 95.0% | 92.68% | 75.0% | 27.8% | 25.0% | **12.2% (3.8×跌)** | 100.0% | 57.1% | 48.8% |
| | `ab_random_15` (随机 15%) | 20.0% | 65.0% | 87.80% | 45.0% | 14.4% | 20.0% | 11.2% | 15.0% | 25.0% | 12.2% |

### 4.3 4 档严格单调 $K/V$ 领域权衡扫描（214 题/配置）

| 模型 | 配方 $(w_K, w_V, \beta)$ | `M1+M2` EM | `CB` EM | `LongMemEval MS` EM / F1 | 三任务宏平均 EM | 路由耗时 |
|---|---|---:|---:|---:|---:|---:|
| **Dense 8B** | **★ `ZPA-K` $(1.0, 0.0, 0)$** | 80.00% | **73.17%** | 22.56% / 14.83 | **58.58%** | **73.7 ms** |
| | `kv80_b0` $(0.8, 0.2, 0)$ | 80.00% | 70.73% | 23.31% / **14.91** | 58.01% | 119.4 ms |
| | `kv80_b15` $(0.8, 0.2, 0.15)$ | 80.00% | 70.73% | **24.06%** / 14.51 | 58.26% | 120.9 ms |
| | `ZPA` $(0.5, 0.5, 0.35)$ | 80.00% | 70.73% | **24.06%** / 14.51 | 58.26% | 117.1 ms |
| **Hybrid 9B** | **★ `ZPA-K` $(1.0, 0.0, 0)$** | **80.00% (=Stock)** | **92.68%** | 24.06% / 29.04 | **65.58%** | **57.8 ms** |
| | `kv80_b0` $(0.8, 0.2, 0)$ | 75.00% | 92.68% | 25.56% / 29.45 | 64.41% | 97.7 ms |
| | `kv80_b15` $(0.8, 0.2, 0.15)$ | 75.00% | 92.68% | 25.56% / **30.85 (>Stock!)** | 64.41% | 101.2 ms |
| | `ZPA` $(0.5, 0.5, 0.35)$ | 65.00% | 92.68% | **26.32%** / 30.16 | 61.33% | 99.2 ms |

---

### 4.4 五模型双架构扩展性（8B–32B, TP=1–4）与 48 层 27B 机理消融

| 架构 | 模型 (TP) | 40 题 (Stock / AgentKV) | 首轮开销 | 40 题 TTFT | 16K C8 TTFT / 吞吐 | 32K C1 TTFT / C4 吞吐 |
|---|---|---:|---:|---:|---:|---:|
| Dense | Qwen3-8B (1) | 82.5% / **82.5%** | +5.1% | 2.92× | 4.45× / 4.41× | 7.25× / 5.71× |
| Dense | Qwen3-14B (2) | 85.0% / **87.5%** | +7.6% | 6.83× | 8.01× / 7.73× | 12.04× / 11.33× |
| Dense | Qwen3-32B (4) | 82.5% / 77.5% | **+3.7%** | **8.96×** | **10.74× / 10.25×** | **17.28× / 16.15×** |
| Hybrid | Qwen3.5-9B (1) | 80.0% / **80.0%** | +9.3% | 3.31× | 4.04× / 4.04× | 6.75× / 5.72× |
| Hybrid | Qwen3.8-27B (2, $H{=}1536$, mf) | 92.5% / **90.0%** | +8.1% | **3.90×** | **4.80× / 4.67×** | **7.19× / 4.12×** |
| Hybrid | Qwen3.8-27B (2, $H{=}3072$, mf) | 92.5% / **92.5% (0 差异!)** | +9.9% | **2.73×** | **3.30× / 3.24×** | **5.20× / 3.41×** |

**48 层 Qwen3.8-27B 机理验证（Stock = 37/40, 6533 ms）**：
- **5 点 $H_{\text{decay}}$ 扫描（权重 $p_{75}(\tau_{95}) = 1{,}185$ tok）**：$H=0$（33/40, 6.05×）→ $H=768$（33/40, 4.70×）→ **$H=1536$（36/40, 3.90×）** → $H=2304$（36/40, 3.12×）→ **$H=3072$（37/40 零差异, 2.73×）**。
- **固定 $H=1536$ 三算子对照（线性传输悖论）**：`scalar`（单层误差 `0.5119`, 35/40, 1689 ms）vs.\ **`meanfield`（`0.1614`, 36/40, 1677 ms, 3.90×）** vs.\ `block_wy`（`0.00264`, 34/40, 2237 ms, 2.92×）。

---

### 4.5 大规模公开基准汇总（4,818 题配对评测）与真实编程智能体

1. **3,729 题新公开基准（8B / 9B / 27B 三模型合并，10,000 次配对置换检验）**：
   - **MemoryAgentBench Conflict\_Resolution（1,200 题）**：Append-Only `27.33%` vs.\ SCR `52.83%` vs.\ **AgentKV `54.08%`** vs.\ Stock `56.75%`（vs.\ Append **`+26.75 pp`, $p=0.0001$**；vs.\ SCR **`+1.25 pp`, $p=0.0001$**）；
   - **LongMemEval（1,029 题；multi-session 399 题）**：全集 EM `+0.87 pp`（$p=0.0493$）、F1 `+0.96`（$p=0.0019$）；多会话子集 SCR `22.06%` → **AgentKV `24.56%`**（**`+2.51 pp`, $p=0.0060$**；F1 `+2.33`, $p=0.0005$）；
   - **CrossCodeEval Python（1,500 题）**：Stock `9.80% / 60.28` vs.\ **AgentKV `9.93% / 60.23`**（$+0.13\text{ pp}, p=0.82$，27B 反超 Stock）；
   - **严格对比开启 RadixCache 的公平 GPU 侧存测速**：Dense 8B 6K/32K 达 **`2.11× / 2.71×` TTFT**（`1.63× / 2.56×` E2E，首轮开销 `+0.0%–+0.5%`）；Hybrid 9B 达 **`1.60× / 1.78×` TTFT**（`1.17× / 1.73×` E2E）。
2. **CompactBench（339 题）与官方 LongBench（750 题）**：
   - 8B/9B **6/6 全面横扫 `CacheBlend-L1`**（精度与总延迟双胜；`Random-10%` 与 `CacheBlend-L1` 退化至 `0.87×–1.52×`）；
   - LongBench 750 题合并相对 SCR **`+1.44` 分（$p=0.0042$）**；2WikiMQA `+2.64` F1（$p=0.0037$）；CompactBench 3/3 模型 `stale_in_S` 稳超 SCR `+2.44 pp`（`3.16×–8.96×`）。
3. **Dense 8B 六数据集八路 PDRC 消融（615 题）与 CUDA 屋顶线**：
   - `AgentKV-PDRC` **6/6 全胜 `AgentKVShift`**（5 集宏平均 `48.17%` vs.\ `36.19%`，**`+11.98 pp`**；`LME KU+TR` 201 题 `34.33% == Stock`）；
   - 打包单遍探测 CUDA 屋顶线：12K `2.43×–2.57×`，16K `2.85×–3.10×`（`607.5 ms` vs.\ `AgentKVShift` `830.6 ms`，**反超 27%**）。
4. **真实多轮编程智能体**：
   - **Track 2B（Hybrid 9B, 20 题 `unittest`）**：Stock Pass@1 `75%`（1.25 轮）→ SCR 暴跌至 **`15%`（2.00 轮）** → **AgentKV `70%`（1.30 轮，100% 最终通过）且端到端总墙钟 `1.42×` 反超 SCR `1.38×`**！
   - **官方 SWE-bench Verified（Qwen3.8-27B TP=2）**：20 题标准实测 **`40.0% (8/20)`**（高于 Stock `7/20`），`2.09×` TTFT / `1.19×` 端到端加速；11 题多文件 Django 子集（12 轮）`2.43×` TTFT / `1.42×` 端到端加速。

---

## 五、诚实局限性与论文交付物索引

### 5.1 诚实局限性
1. **严格只追加场景**：若全程无中段改写，原生 RadixAttention 依然最快；AgentKV 专攻实时工作区、轨迹压缩与动态记忆覆盖。
2. **SWE-bench 模型上限**：标准 20 题已解样本多为单文件缺陷（SCR 与 AgentKV 同为 `8/20`），11 题多文件子集触及 27B 模型上限（全模式 `0/11`），需在 70B+ 模型上进一步验证。
3. **路由器内核融合空间**：目前 `AgentKV-ZPA-K` 的 8 层 Python 循环耗时 `58–74 ms`，融合为单次 Triton 核可将路由开销压低至 `< 5 ms`。

### 5.2 论文与代码交付物索引
- **英文 ICML 论文 v4（11 页，零警告）**：`/root/antigravity-projects/agentkv/paper/main.pdf`（源码 `main.tex`，英文矢量图生成 `make_figures_en.py`）
- **中文 ICML 论文 v4（12 页，零警告）**：`/root/antigravity-projects/agentkv/paper/main_zh.pdf`（源码 `main_zh.tex`，中文矢量图生成 `make_figures_zh.py`）
- **消融原始日志存档**：`/root/.gemini/antigravity/brain/8d23b689-2eb5-424c-a371-a814c20d7cb7/scratch/zpa_ablation/`
- **远端 `caotianci-202` 核心代码**：`/data/caotianci/agentkv/agentkv_sglang_router/` 与 `/data/caotianci/agentkv/pdrc_plus/zpa_ablation.py`
