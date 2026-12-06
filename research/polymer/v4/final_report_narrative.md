# CCMP-v4 Research — Bounded Multiscale Polymer Covariance（针对性模型修复报告）

**状态**：RESEARCH_CANDIDATE_NOT_FROZEN。新参数只属于候选研究版本（`v4/code/ccmp_params_v4_candidate.json`），不覆盖 CCMP-v2。

**约束**：
- 未访问 Chromocon 仓库、FIT 或 held-out XYZ；
- 未修改 Initialization Contract；
- 未运行 Chromocon reconstruction 或 EM；
- 未标定细尺度随机 polymer prior；
- 未重新研究 spline refinement，也未设计 Level 2/3。

**数据角色**：
- 新参数只在 Su 2020 IMR90 chr2 上拟合（training）。
- chr2p replicate、chr21 50 kb、chr21 G1、Bintu 2018 以及 Su 2020 genome-scale 此前都参与过研究决策，统称 **external development validation**，不宣称为独立盲测。

**证据标注**：[E] 数值实验，[D] 数学推导（`MATH_derivations.md`），[A] 设计选择。

全部数值来自 `results/report_tables.md`（附录 A，由 `scripts/v4_10_tables.py` 从结果 JSON 生成）。

---

## 0. 决策摘要

| 判定项 | 结论 | 主要依据 |
|---|---|---|
| UNBOUNDED_DIFFUSION_REMOVED | **YES** | 对每个固定 η，K_η 为 PSD，变差函数 < 2Σλ_c c_c = 3.23 µm²/轴（xy），与 η 无关 [D]（`MATH_derivations.md` §2）。对抗性 η 下上确界 3.19 [E]。D 与 η 固定的 D_fix 在 20–250 Mb 逐位一致。legacy 在 +3 sd η 下 MSD(240 Mb) = 6.46，在交替 η 下为 7.43（§3） |
| DENSITY_CALIBRATION_PRESERVED | **PASS** | 4 个数据集上 500 kb 密度的中位数、sdlog、q99 和 lag-1 与 A 相当；N 变体 A/B 中位数之差 ≤ 0.03（数据 0.02–0.05）；条件化后密度分位数与先验差 ≤ 0.01–0.02（§2、§4） |
| FOLDING_CALIBRATION_PRESERVED | **PASS**（N 变体） | 1 / 2 Mb R/L 中位数与数据差 ≤ 0.03（G1 为 0.08，A 同样为 0.10）；MSD 0.5–4 Mb 与 C1 差 ≤ 5 %；密度–折叠耦合 −0.09 至 −0.12（数据 −0.10 至 −0.18）。在 time-change 族中，AB 变体无法同时保持 A/B 共享密度与 A/B 折叠差异（§1.3），因此 AB 变体不进入推荐 |
| LONG_CHAIN_STATISTICS | **INCONCLUSIVE** | ≤ 140 Mb 的 chr2 MSD 与数据相差 −8 % 至 +1 %，优于 A；但 chr2 tracing > 150 Mb 的下降和端到端² 1.74 未重现（候选 3.21）。Su 2020 genome-scale 3 个数据集 × 23 条染色体不支持一致的下降，因此按要求未加入非平稳 territory component（§3） |
| CONDITIONAL_GENERATION_COMPATIBILITY | **PASS** | Position–Contrast + Matheron + H¹ lifting 只替换协方差对象；hard FIT 残差 ≤ 3.6e−15 µm，条件协方差数值 PSD；90 % 覆盖率 0.874–0.902；远场 η 泄漏为 A 的约 40 %（§4） |
| ESS_CONVERGENCE | **FAIL**（严格判据） | 稀疏（1 / 5 Mb）满足 R̂ < 1.01 且 ESS > 400；锚点 ≥ 1 / Mb 与 484 单元全链时，两模型在 4 × 2000 下都未满足（旧模型同样，不是本轮引入的回归）；D 的 ESS / iteration 约为 A 的 0.75 倍。held-out 预测指标对预算稳定：三倍链长下 D − A 的 ΔLPD_3D 变化 ≤ 0.006，包括严格判据 FAIL 的 1 / Mb 情形（§5.1、§5.2 第 4 点） |
| EXTERNAL_HELDOUT_PREDICTION | **PASS**（有一个记录在案的例外） | Su chr21、G1、chr2p 与 Bintu 共 18 个（数据集 × 配置）组合，含稀疏 hard FIT 与真实 30–200 kb 密集配置：LPD_xy 18/18 显著改善；LPD_3D 12/18 显著改善，5/18 无显著差异，1/18 显著变差（chr2p 重复成像 1 / Mb：−0.039 [−0.058, −0.023]，损失在 z 通道，来自成像 z 坐标系不迁移，各向同性回退只部分恢复；§5.2 第 2 点）；RMSE 变化 ≤ 1 %；指标对预算稳定（T13）。A/B 变体无增益（E − D 为负）。全部属于 external development validation |

**唯一推荐的 bounded candidate：CCMP-v4-N**（§6.1）。
- 中性 S/M/T，S 与 M 在 η 的 time change 下有界，T 留在基因组坐标。
- κ_S = 3.0，κ_M = 2.6；参数见 `code/ccmp_params_v4_candidate.json`。
- 状态 RESEARCH_CANDIDATE_NOT_FROZEN，不覆盖 CCMP-v2。
- z 幅度因子 (λ_{M,z}, λ_{T,z}) 属于成像测量坐标系，必须用该成像数据自身在短程与长程的 z / xy MSD 比确定；各向同性回退只在数据接近各向同性时合适（§5.2 第 2 点）。

**仍存在的阻断**（§6.2）：
1. A/B 密度–折叠分工在 time-change 族中不可同时满足；
2. > 150 Mb 的 territory / 端到端距离；
3. z anisotropy 不随成像迁移（chr2p 重复、Bintu），是 held-out 中唯一显著变差情形的来源；
4. 锚点密集或全链时的 η 采样收敛；
5. 两模型的 held-out 90 % 3D 覆盖率都偏低（0.58–0.83）；
6. 5–10 kb 尺度只有合成证据；
7. 全部 held-out 证据都是 external development validation。

---

## 1. 模型

### 1.1 Bounded multiscale time-change covariance [D]

X(g) = x₀ + Z(g)，Z | η ~ GP(0, K_η)。每个轴上：

K_η^{(a)}(g,g′) = λ_{S,a} k_S(τ_S(g) − τ_S(g′)) + λ_{M,a} k_M(τ_M(g) − τ_M(g′)) + λ_{T,a} k_T(g − g′)

其中：
- τ_S = ∫ a_S(η) dg，τ_M = ∫ w_AB a_M(η) dg，a_c = exp(κ_c(η − η₀)) > 0；
- k_c 为原 powered-exponential 族；
- territory 分量保持原始 genomic coordinate，不受局部 density warp 影响；
- η 沿用 v2 的 AR(1) + 全局 copy effect 结构，在每个 500 kb 单元内为常数。

性质：
- **命题 1**：对固定 η，协方差 PSD（Bochner + 单调映射回拉 + 正权求和）。
- **命题 2**：Var(Z(g) − Z(g′) | η) < 2Σ_c λ_{c,a} c_c，对任意 η 实现、任意 genomic separation 成立。界与 η 无关，因此 η 积分后同样有界。
- 平移、相对位置与核尺度 anisotropy 由同一个逐轴协方差 `cov_X(eta, a)` 实现，在先验 / Matheron 采样、η 边际似然和条件协方差中统一使用。单元测试用暴力多元正态逐比特核对了这一一致性。

### 1.2 η → warp 映射：小距离近似在 500 kb 失效 [D + E]（T1–T2）

- 500 kb Greville 间距上，S 分量（ℓ_S = 0.163 Mb）已达饱和值 2c 的 **99.6%**，弹性只有 0.036，在 spline 层面相当于白噪声；M 分量为饱和值的 5%，弹性 1.22。
- 题述的小距离近似 a = exp(2η/α) 在精确 V2-spline 计算中只给出 **density slope 0.49**（应为 1），并引入 folding 耦合 d log(R/L)/dη = 0.18。
- 以 spline 轮廓精确响应为准则（log L(ζ) − log L(0) ≈ ζ，ζ ∈ [−0.5, 0.5]，折叠耦合 ≈ 0），在 (κ_S, κ_M) 网格上选出 **κ_S = 3.0，κ_M = 2.6**：slope 1.005，最大偏差 0.068，折叠耦合 0.013。
- 分工：压缩侧（ζ < 0）主要由 S warp 承担（重新关联相邻 Greville 值），扩张侧（ζ > 0）由 M warp 承担。

### 1.3 A/B density compensation：在 time-change 族中与 A/B folding 差异互斥 [D + E]（T3）

在同质区域，Greville 值的分布只依赖 (a_S, w_X·a_M)。由于 S 饱和，500 kb 密度与 1–2 Mb 折叠都只由 w_X·a_M 决定。因此 A/B 共享密度 ⟺ w_B·a_M(δ_B) ≈ 1 ⟺ A 与 B 完全相同。

| 变体 | B − A log 密度 | A − B log(R/L) |
|---|---|---|
| legacy v2-AB | +0.008 | 0.134 |
| bounded 未补偿 | −0.226 | 0.138 |
| bounded 补偿（δ′_B = 0.318，有效速率比 0.995） | −0.001 | 0.001 |

**结论**：A/B density compensation 在 bounded time-change 族中仍然必要，因为数据中 A/B 共享密度；但补偿会抹去 A/B 折叠差异。AB 变体的 density/folding 信息分工被破坏。neutral 变体不受影响（耦合 0.013）。若要同时保留两者，需要有界的 compartment-dependent amplitude，例如 σ(g)σ(g′)k(Δτ)，这超出了本轮指定的族，未研究。

### 1.4 最小范围重新标定（只用 chr2）[E]（T4–T5）

- **固定**：全部长度尺度与指数、w_B、pA、φ、σ_a（v2 值）；κ 取推导值。
- **拟合**：
  1. γ²，即 S、M 的共同幅度，吸收旧模型的均值缩放 exp(2μ)：1.227；
  2. σ_e：0.197（v2 为 0.147）；
  3. c_T：1.21（v2 为 0.737），用 xy MSD 20–80 Mb，即 v2 territory check 的 lag；
  4. 核尺度 z anisotropy (λ_M,z, λ_T,z) = (0.25, 0.17)，只影响 z。
- 数据显示 z 方向的核尺度压扁在 5 Mb 以上已远强于光学 zf = 0.6（z MSD 在 20–80 Mb 仅 0.26–0.49），单一 zf 无法表达，所以需要 (4)。
- **chr2 拟合**：密度、折叠、短 lag MSD 与 C1 在数据的 0–5% 内；xy MSD 20/40/80 Mb 为 1.02/1.36/2.09（数据 0.97/1.37/2.29）。

---

## 2. Task A — 先验统计保持（T6、T7）

比较对象：
- A = legacy-N，B = legacy-AB，C = legacy 固定 η，D = bounded-N，E = bounded-AB（未补偿），E_comp，D_fix。
- 所有模型使用同一前向测量模型（v2：噪声、z 因子、经验缺失）、同一 V2 reference spline 几何、相同种子和 200 条链；统计按各数据集真实 A/B 标签分层。

**500 kb density**（D vs A vs 数据）：

| 数据集 | 中位数（数据 / A / D） | sdlog | q99 | P(ρ>2) | lag-1 |
|---|---|---|---|---|---|
| chr2（train） | 0.876 / 0.888 / 0.893 | 0.418 / 0.407 / 0.414 | 2.05 / 2.01 / 2.07 | 0.012 / 0.010 / 0.013 | 0.25 / 0.27 / 0.28 |
| chr2p | 0.927 / 0.923 / 0.910 | 0.407 / 0.407 / 0.411 | 2.11 / 2.08 / 2.08 | 0.015 / 0.014 / 0.015 | 0.23 / 0.27 / 0.28 |
| chr21 50 kb | 0.887 / 0.922 / 0.930 | 0.442 / 0.399 / 0.405 | 2.35 / 2.05 / 2.10 | 0.025 / 0.013 / 0.014 | 0.30 / 0.25 / 0.26 |
| chr21 G1 | 0.961 / 0.922 / 0.925 | 0.445 / 0.400 / 0.402 | 2.52 / 2.06 / 2.11 | 0.039 / 0.012 / 0.015 | 0.32 / 0.26 / 0.26 |

- D 与 A 在所有数据集上相当，尾部略好于 A。chr21 两组数据的上尾比两模型都重（v2 已知，未恶化）。
- η 固定（C、D_fix）会使 sdlog 下降 0.02–0.03、q99 下降约 0.15、P(ρ>2) 减半，说明 η 场在新模型中仍承担密度变异。
- **A/B 共享密度**：D（N 变体）A/B 中位数之差 ≤ 0.03，数据为 0.02–0.05。E 中 B 比 A 低 13–16%，违背共享密度。E_comp 共享密度，但整体密度上移约 10%。

**1 / 2 Mb R/L folding**：
- D 的 W2 / W4 中位数与数据差 ≤ 0.03（chr2、chr2p、chr21）；G1 为 0.08，A 同样偏差（0.10）。
- A − B 折叠差异：
  - 数据：0.13–0.22；
  - B（legacy-AB）：0.06–0.11；
  - E：0.11–0.14；
  - D、A、E_comp：≈ 0（−0.02 至 +0.03）。
- mixed 窗口与 pure 窗口的行为与 A 相同。
- density–folding 耦合（窗口 log L 与 log(R/L) 的相关）：D 为 −0.09 至 −0.12，A 为 −0.13 至 −0.15，数据为 −0.10 至 −0.18。

**短尺度结构**：MSD 0.5–4 Mb 与 C1 的差异 ≤ 5%，与 A 相当。

**结论**：去除 diffusion 后，短尺度密度与中尺度折叠没有受损（N 变体）。

---

## 3. Task B — 长链机制（T7、T8，`v4_05_long_chain.json`、`v4_06_chr2_exact.json`）

1. **随机 scaling 导致的 diffusion（必须消除）——已消除** [D + E]。
   - bounded D 的 MSD 与 η 固定的 D_fix 在所有长度上逐位一致（240 Mb 时均为 3.18 µm²/轴）。
   - 对抗性 η 模式（常数 ±3 / ±6 sd、阶跃、10 Mb 交替）下变差函数上确界为 3.19，低于解析界 3.23。
   - legacy：A − C_N 在 240 Mb 为 +0.79 µm²；常数 +3 sd 的 η 下 MSD(240) = 6.46，交替模式下为 7.43，即无界且依赖实现。
2. **A/B 带来的额外长程方差**：
   - legacy B − A = +0.22 µm²（240 Mb）；
   - bounded E − D ≈ 0，因为 A/B 只作用于 M warp，长程由 T 主导，T 不受 warp 影响。
3. **η 固定后仍存在的 territory mismatch**（chr2 真实 242 Mb 与相同 locus 的精确模型期望比较）：
   - 数据 xy MSD 在约 140 Mb 达到峰值 2.79，然后下降到 2.11（235 Mb）；端到端² 为 1.74。
   - D 在 ≤ 140 Mb 与数据相差 −8% 至 +1%，优于 A（80–120 Mb 低 11–14%）；但在 ≥ 160 Mb 持续上升至 3.20，端到端² 为 3.21（数据的 1.85 倍，A 为 3.18）。
   - Rg²：D 0.95，数据 0.93，A 0.90。
   - 敏感性：用 20–235 Mb 重拟 c_T 得 1.03；结果是 80 Mb 低 16%，而 235 Mb 仍高 34%，端到端² 为 2.84。平稳 territory 核无法产生下降。
4. **跨数据、染色体、细胞的证据**（Su 2020 genome-scale，3 个数据集 × 23 条染色体，去偏移形状 MSD(s) − MSD(3 Mb)）：
   - 最大间隔处出现下降的只有 chr1、chr3（3/3 数据集），chr6 部分出现。
   - chr2 在 genome-scale 数据中继续上升（+0.01 至 +0.12），与 chr2 tracing 的下降矛盾。chr4、chr5 和短染色体的上升高于模型。
   - 数据 − D 的残差在 0 附近分散（大多在 ±0.6 µm²），无一致符号。
   - **判断**：> 150 Mb 的下降与端到端回折缺乏跨数据一致证据，不引入非平稳 territory component。按要求不为一条 chr2 MSD 曲线增加复杂度。

**整链统计**（20–250 Mb，无噪声）：
- D 的轮廓长度 CV 为 6–10%，与 A 的 7–10% 相当，η 固定时为 2%。
- Rg² 随长度单调增加；z 方向 Rg² 为 0.08–0.20，符合扁平核。

---

## 4. Task C — 条件生成兼容性

（T9、F5，`v4_07_conditional.json`）

**设置**：
- 120 Mb 链（240 个 500 kb 单元），各向同性坐标系（zf = 1）。
- 每个模型的真值从**它自己的先验**中抽取，每种配置 12 个真值。这是自洽检验：条件统计汇总后应重现先验，覆盖率应达名义水平。
- 条件化沿用 v3 管线：
  - 稀疏配置使用 hard FIT 线性约束 + Matheron；
  - cluster 配置使用 Position–Contrast（scheme C）+ H¹ lifting。
  - 新模型只替换协方差对象 `cov_X(eta, a)`。
- η 采样：4 链 × (150 burn + 100 kept, thin 2)。
- 配置：
  - no FIT；
  - 单锚点（60 Mb）；
  - 稀疏（1 / 5 Mb）；
  - 稀疏 + 40 Mb 空缺（40–80 Mb）；
  - 端粒外推：锚点只在 40–80 Mb，每 2 Mb 一个，两端各外推 40 Mb；
  - 稀疏 + 四个 10 kb cluster（弦长 0.6 µm）；
  - 稀疏 + 一个 1 Mb 区间，弦长人为设为 3 µm（密度异常）。

**结果**（D = bounded-N，A = legacy-N）：

| 检查 | D | A |
|---|---|---|
| hard FIT 残差（全部配置，含 cluster + lifting） | ≤ 3.6e−15 µm | ≤ 3.1e−15 µm |
| 条件协方差最小相对特征值 | ≥ −7e−13（数值零） | ≥ −8e−13 |
| 单锚点，距锚点 20–45 Mb 的条件方差（每轴） | 1.17 | 1.13 |
| 40 Mb 空缺中心（10–20 Mb）条件方差 | 0.56 | 0.57 |
| 端粒外推 20–45 Mb 条件方差 | 0.97 | 0.94 |
| 90 % 真值覆盖率（汇总，6 种 FIT 配置） | 0.874–0.902 | 0.834–0.905 |
| 条件 500 kb 密度 q5 / q50 / q95（稀疏配置；先验 no FIT） | 0.45 / 0.95 / 1.79（0.45 / 0.95 / 1.79） | 0.44 / 0.92 / 1.68（0.44 / 0.92 / 1.69） |
| 条件 2 Mb log(R/L) 中位数（各配置范围；先验） | −0.909 至 −0.919（−0.914） | −0.922 至 −0.932（−0.925） |
| 异常区间：单元 η 后验偏移（先验 sd） | +2.72 | +2.98 |
| 异常区间：远场（> 10 Mb）η 平均偏移 | +0.27 | +0.68 |
| 异常区间：条件密度中位数（µm/Mb） | 3.30 | 3.27 |

**解读**：
1. **Hard FIT 与 PSD**：所有配置都在机器精度上精确插值锚点，条件协方差为数值 PSD。原因是条件化只用到 `cov_X` 的 Cholesky 和线性约束，与协方差的具体形式无关。
2. **远场**：
   - 条件方差随距锚点的距离增大，但受命题 2 约束：单锚点时，Var(X(g) | X(g₀)) ≈ Var(Z(g) − Z(g₀)) < 3.23 µm²/轴。
   - 在 ≤ 45 Mb 的测试范围内，D 与 A 的条件方差几乎相同（差 ≤ 4 %）。这是因为两者在 ≤ 80 Mb 都被标定到相同的 MSD。
   - 差别只在 > 100 Mb 出现：A 继续线性增长，D 饱和。
3. **η 自适应**：
   - 异常区间都由局部 η 吸收，两个模型的条件密度都在 3.3 µm/Mb 左右，即先验 q99 之外。
   - D 的远场泄漏只有 A 的约 40 %。在 A 中，异常长度可以部分由全局 copy effect σ_a 和沿链累积的 increment scaling 解释；在 D 中，η 只改变局部时间尺度。
4. **条件统计保持**：
   - 除异常区间配置外，条件化后的密度分位数和 2 Mb 折叠都与各自先验一致（差 ≤ 0.01–0.02），即条件化不会扭曲 500 kb 密度或 1–2 Mb 折叠。
   - 在异常区间配置中，汇总密度中位数上移：D 为 +6 %（0.95 → 1.01），A 为 +13 %（0.92 → 1.04）。这是第 3 点所述远场 η 泄漏的直接后果，D 的泄漏较小。
5. **覆盖率**：
   - D 汇总覆盖率为 0.874–0.902，与名义 0.90 一致。每格只有 12 个真值，单格内真值之间相关，单格波动约 ±0.05。
   - A 在单锚点和 cluster 配置中略低（0.834、0.856）。
6. **H¹ lifting 接口**：
   - lifting 只消费 coarse 样本 c₀ 和 cluster 约束，不依赖先验形式。
   - cluster 配置在 D 上 FIT 残差为 3.6e−15，单元测试 `test_lifting_interface` 的残差为 8.9e−16。接口兼容。

**结论**：CONDITIONAL_GENERATION_COMPATIBILITY = **PASS**。

---

## 5. Task D — 收敛的 ESS 与外部 held-out 评价

### 5.1 多链 ESS（T10、T11，`v4_08_ess.json`）

**协议**：
- 4 条链，过度分散初值（η 均值 + 2 × 先验 sd）。
- burn 300，每链保留 2000（chr21）/ 800（chr2 全链 484 单元）。
- 指标：rank-normalized split R̂、bulk / tail ESS（Vehtari et al. 2021），逐 η 单元、mean η、log-likelihood；条件 500 kb 密度分位数的 MCSE；短预算相对长链的误差。
- 严格判据：所有 η 单元 R̂ < 1.01，且 bulk / tail ESS > 400。

| 问题（真实 trace） | A legacy-N：max R̂ / min bulk ESS | D bounded-N：max R̂ / min bulk ESS | 严格判据 |
|---|---|---|---|
| chr21，1 / 5 Mb 锚点（4 traces） | 1.004–1.006 / 1291–2060 | 1.005–1.009 / 751–1649 | 两者 PASS |
| chr21 dense_k2_50kb，Position–Contrast（2 traces） | 1.004, 1.026 / 1439, 283 | 1.006, 1.032 / 1476, 169 | 1/2 PASS（两者相同） |
| chr21，1 / Mb 锚点（4 traces） | 1.019–1.061 / 90–371 | 1.022–1.059 / 67–279 | 两者 FAIL |
| chr2 全链 242 Mb，1 / 5 Mb（2 traces，每链 800） | 1.027–1.030 / 205–287 | 1.025–1.032 / 190–312 | 两者 FAIL |

补充：
- mean η 与 log-likelihood 的 R̂ 在全部问题中 ≤ 1.035。
- 条件密度分位数（q5 / q50 / q95）的 MCSE 在 log κ 上为 0.011–0.036，即相对误差 1–4 %，两模型相同。
- D 的 bulk ESS / iteration 为 A 的 0.48–1.05 倍（中位数约 0.75）。
- 短预算误差（后验均值误差 / 后验 sd 的 rms）：
  - 4 × (300 + 250) 下，稀疏为 0.06–0.09，1 / Mb 为 0.14–0.24，两模型相同；
  - 旧协议规模（4 × (10 + 3)）下为 0.36–0.94，不可用。

**判断**：
- 收敛困难来自锚点密集时 η 后验的强似然约束，elliptical slice 步长随之变小。bounded 协方差本身不引入新的收敛问题：R̂ 与 legacy 相当，但 ESS / iteration 约低 25 %。
- 稀疏条件化满足严格判据。
- 锚点密集（≥ 1 / Mb）以及 484 单元全链时，4 × 2000 仍未满足逐单元 R̂ < 1.01，旧模型同样如此。

### 5.2 外部 held-out XYZ：旧模型 vs bounded（T12、T12s、T13、F6，`v4_09_heldout_*.json`）

**协议**：
- 沿用 v3 Task C：anchor 选取、cluster、nugget、以 anchor 质心中心化、held-out 分类。
- 稀疏配置（orig_r0.2 = 1 / 5 Mb，orig_r1 = 1 / Mb）对所有模型使用 hard FIT。
- 真实 30–200 kb 密集配置（Su dense_k2_50/100/200kb、dense_k3_50kb；Bintu pair_30/60/90kb、triple_30kb）对所有模型使用 Position–Contrast + H¹ lifting。
- 正式预算：4 链 × (200 burn + 200 kept, thin 2)，不再使用 10 + 12。
- 指标：
  - LPD 用 η 混合高斯预测密度计算（每个 held-out locus，单位 nats）；
  - RMSE 用 η 积分后的预测均值；
  - 覆盖率基于 χ² 检验；
  - 配对差的 95 % CI 用 trace-level bootstrap（1000 次）。
- 数据角色：参数只在 chr2 上拟合，以下数据此前都参与过研究决策，属于 **external development validation**。

**主要结果**（全部 held-out loci；括号内为 95 % CI；Δ = 新 − 旧，> 0 有利于新模型）：

| 数据（traces） | 配置 | ΔLPD_3D | ΔLPD_xy | Δ 平方误差 (µm²) |
|---|---|---|---|---|
| Su chr21 50 kb（100） | 6 个配置 | +0.018 至 +0.047，6/6 CI > 0 | +0.033 至 +0.044，6/6 CI > 0 | −0.0012 至 −0.0069，6/6 CI ≤ 0 |
| Su chr21 G1（60） | 6 个配置 | +0.020 至 +0.052，5/6 CI > 0（orig_r0.2 为 [−0.004, +0.050]） | +0.050 至 +0.081，6/6 CI > 0 | −0.0069 至 +0.0011（orig_r1 +0.0011 [+0.0002, +0.0019]，RMSE 0.511 → 0.512） |
| Su chr2p 重复 250 kb（40） | 2 个稀疏配置 | orig_r0.2 +0.044 [+0.008, +0.074]；orig_r1 **−0.039 [−0.058, −0.023]** | +0.035 至 +0.048，2/2 CI > 0 | orig_r0.2 −0.0092 [−0.0133, −0.0053]；orig_r1 +0.0003（CI 包含 0） |
| chr2p，D_isoz 归因检验 | 2 个稀疏配置 | orig_r0.2 +0.042 [+0.028, +0.060]；orig_r1 −0.025 [−0.037, −0.015] | orig_r0.2 +0.039 [+0.027, +0.053]；orig_r1 −0.017 [−0.025, −0.008] | orig_r0.2 −0.0051；orig_r1 +0.0010 [+0.0001, +0.0018] |
| Bintu 2018 chr21 28–30 Mb（148） | 4 个密集配置 | −0.005 至 +0.004，CI 全部包含 0 | +0.061 至 +0.067，4/4 CI > 0 | ≈ 0（CI 包含 0） |
| Bintu，D_isoz 归因检验 | 4 个密集配置 | +0.064 至 +0.067，4/4 CI > 0 | +0.041 至 +0.044 | −0.0007 至 −0.0009，CI < 0 |

**解读**：
1. **整体上没有预测能力下降，只有一个显著例外。**
   - 四个数据集共 18 个（数据集 × 配置）组合（chr21 6、G1 6、chr2p 2、Bintu 4）：
     - LPD_xy：18/18 的 CI > 0；
     - LPD_3D：12/18 的 CI > 0，5/18 包含 0（Bintu 4 个、G1 orig_r0.2），1/18 的 CI < 0（chr2p orig_r1，−0.039，见第 2 点）。
   - RMSE 基本不变：差 ≤ 1 %，Δ 平方误差的绝对值 ≤ 0.0092 µm²，因为 η 积分后的预测均值主要由锚点决定。
   - 改善主要来自预测方差的形状更合理。90 % xy 覆盖率提高 0.01–0.03，例如 chr21 dense 从 0.79–0.80 提高到 0.81–0.83。
   - 但两模型在全部配置中的 90 % 3D 覆盖率都只有 0.58–0.83，仍然 overconfident。这是 v2 / v3 已知的、与 diffusion 无关的共同问题，未在本轮处理。
2. **LPD_3D 未改善或变差的情形都在 z 通道，与成像 z 坐标系有关**（`MATH_derivations.md` §6）：
   - 候选的 z 幅度因子 (λ_{M,z}, λ_{T,z}) 只在 chr2 的 5–80 Mb z MSD 上拟合，按 zf_ds / 0.6 缩放到其他数据集，隐含的 z / xy MSD 比随尺度下降。
     - Su chr21：数据在 0.25 Mb 时为 0.73，10 Mb 时为 0.36。候选为 0.72 至 0.33（0.25–5 Mb 内差 ≤ 0.10），旧模型恒为约 0.8。
     - chr21 G1：≤ 0.5 Mb 时差 ≤ 0.05，1–5 Mb 时候选低 0.12–0.20（旧模型高 0.12–0.18）。
   - **Bintu 2018**：数据在 0.3–1.5 Mb 上 z / xy ≈ 1.0，几乎各向同性。将 z 因子改为各向同性（D_isoz，只作为归因检验，不作为新标定）后，ΔLPD_3D 变为 +0.064 至 +0.067，xy 与 3D 都显著优于旧模型。归因完整。
   - **Su chr2p 重复成像，1 / Mb**（唯一显著变差的情形）：
     - 数据 z / xy 在 0.25 / 0.5 / 1 / 2 / 5 Mb 为 0.89 / 0.85 / 0.80 / 0.73 / 0.58，介于候选（0.79 / 0.67 / 0.55 / 0.47 / 0.41；z MSD 在 1–2 Mb 低 32–38 %）与各向同性（约 0.87，长程过圆）之间。
     - D：xy +0.035，近似 z 部分（LPD_3D − LPD_xy）−0.074。
     - D_isoz：近似 z 部分约 −0.008，接近旧模型；但 xy 变为 −0.017，3D 为 −0.025。原因是 η 在三轴间共享：各向同性因子使长程 z 先验方差过大，z 锚点数据经 η 后验影响 xy 预测。
     - 因此两种现有 z 设定都不适合该重复成像，归因到 z 坐标系只是部分的。按该数据集自身的 z / xy 曲线拟合 z 因子需要使用 held-out 数据，本轮不做。
     - 同一数据集 1 / 5 Mb 锚点时，两种设定都为 +0.04（CI > 0）。
   - 结论：(λ_{M,z}, λ_{T,z}) 应视为成像数据集特定的**测量坐标系参数**，而非 polymer prior 参数（候选参数文件已注明）。即使同一实验室、同一 locus 的两次成像之间，它们也不迁移。
3. **A/B 变体**（chr21 的 50 条嵌套子集 trace，T12s、T12c）：
   - E − B：ΔLPD_3D 为 −0.029 至 +0.028，5/6 CI 包含 0；orig_r1 为 −0.029 [−0.048, −0.010]。ΔLPD_xy 为 −0.001 至 +0.024，只有 orig_r0.2 的 CI > 0。也就是说，bounded 在 N 变体上的改善没有在 AB 变体上重现。
   - 在相同 trace、相同 held-out loci 上分别比较各协方差族内部的 A/B 标签效应（T12c）：
     - legacy 中 A/B 标签略有帮助：B − A 的 ΔLPD_3D 为 +0.006 至 +0.021，4/6 的 CI 下界 ≥ 0；
     - bounded 中 A/B 标签有害：E − D 的 ΔLPD_3D 为 −0.016 至 −0.032（3/6 CI < 0，另 2 个上界为 0.000），ΔLPD_xy 为 −0.020 至 −0.035（5/6 CI < 0）；只有 orig_r0.2 无显著差异。
   - 这与 §1.3 一致：未补偿的 E 中 B 区密度偏低 13–16 %。held-out 结果因此支持只推荐 N 变体。
4. **预算稳定性**（T13）：
   - 设置：chr21 正式运行的前 16 条 trace，held-out loci 与正式运行完全相同（T13 中逐 trace 断言），链长为正式的三倍，即 4 × (600 burn + 600 kept, thin 2)；配置为 orig_r0.2、orig_r1、dense_k2_50kb。
   - 平均 LPD_3D 随预算的变化：A 为 0.0005–0.0035，D 为 0.0016–0.0090 nats/locus。逐 trace 平均绝对变化为 0.005–0.014（最大 0.091）。RMSE 变化 ≤ 0.0004 µm。
   - D − A 的 ΔLPD_3D（正式 → 长链）：orig_r0.2 +0.011 → +0.010，orig_r1 +0.024 → +0.030，dense_k2_50kb +0.022 → +0.025。均值变化 ≤ 0.006，小于报告的效应量。
   - orig_r1（1 / Mb）正是 §5.1 中严格 R̂ 判据 FAIL 的情形，但它的预测指标在三倍预算下同样稳定。原因是 held-out 预测对 η 积分，对逐单元 η 的慢混合不敏感。因此 held-out 结论不依赖 §5.1 中尚未满足的逐单元收敛。
   - 审计说明：第一次预算检验因 anchor 随机数在配置间顺序消耗，被筛选的子集运行与正式运行的 held-out loci 不一致，因此作废（未随包发布）。修正后 `anchors()` 按固定的配置序列消耗随机数。重新核对全部正式 checkpoint（2524 个配置记录），held-out loci 全部与修正后的规则一致，正式结果不受影响；随后重跑了预算检验。

---

## 6. 推荐与仍存在的阻断

### 6.1 唯一推荐的 bounded candidate：**CCMP-v4-N**

| 项 | 值 |
|---|---|
| 协方差 | K_η = k_S(Δτ_S) + k_M(Δτ_M) + k_T(Δg)，逐轴幅度因子；全部 500 kb 单元标为 U（不使用 A/B 标签） |
| warp | a_S = exp(3.0 ζ)，a_M = exp(2.6 ζ)，M 坐标权重 w_U = 0.689；T 不 warp |
| S | c = 0.02135，ℓ = 0.163 Mb，α = 1.51 |
| M | c = 0.3804，ℓ = 3.652 Mb，α = 1.255 |
| T | c = 1.213，ℓ = 100 Mb，α = 1.569 |
| η | v2 AR(1)（φ = 0.487，σ_e = 0.197）+ 全局 copy effect σ_a = 0.07，均值 0 |
| z 因子 (S, M, T) | (zf, 0.252, 0.174)，chr2 坐标系，按 zf_ds / 0.6 缩放；属于测量坐标系参数，见 §5.2 第 2 点 |
| 变差函数界 | xy 每轴 3.23 µm²，与 η 无关 |
| 平移 | τ₀² = 25 µm² |
| 文件 | `code/ccmp_params_v4_candidate.json`（状态 RESEARCH_CANDIDATE_NOT_FROZEN；不覆盖 `v2/code/ccmp_params_v2.json`） |

**不推荐 bounded-AB**（E 或 E_comp）：
- 未补偿的 E 违背 A/B 共享密度（B 低 13–16 %）；
- 补偿后的 E_comp 抹去了 A/B 折叠差异，与 N 无法区分，且整体密度上移约 10 %。
- 这与 v2 的结论一致：AB 不作为默认。

### 6.2 仍存在的科学阻断

1. **A/B 密度–折叠分工在 time-change 族中不可同时满足**（§1.3，[D + E]）。
   - 若需要 A/B 折叠差异，同时保持共享密度，需要有界的 compartment-dependent amplitude，例如 σ(g)σ(g′)k(Δτ)。这超出本轮指定的族。
   - 对默认 N 变体没有影响。
2. **> 150 Mb 的 territory / 端到端距离**（§3，LONG_CHAIN_STATISTICS = INCONCLUSIVE）：
   - chr2 tracing 显示 MSD 在约 140 Mb 后下降，端到端² 为 1.74；候选为 3.21。
   - Su 2020 genome-scale 中 3 个数据集 × 23 条染色体不支持一致的下降，chr2 在 genome-scale 中继续上升。
   - 按要求未引入非平稳 territory component。
   - 对无锚点的全染色体远场形状，候选的端到端距离可能偏大约 1.8 倍；有锚点时远场由锚点决定（§4）。
3. **z 核尺度 anisotropy 不随成像迁移**（§5.2 第 2 点，`MATH_derivations.md` §6）：
   - (λ_{M,z}, λ_{T,z}) 适用于 Su 2020 chr21 / G1，不迁移到 Su 2020 chr2p 重复成像和 Bintu 2018。
   - chr2p 1 / Mb 是 held-out 中唯一显著变差的情形（ΔLPD_3D −0.039）。各向同性回退只部分恢复（−0.025），因为 η 在三轴间共享，长程 z 失配会经 η 后验影响 xy。
   - 应用到任何成像数据之前，必须用该数据自身在短程与长程的 z / xy MSD 比确定 z 因子；各向同性回退只在数据接近各向同性时合适（Bintu）。
   - 本轮未对任何验证数据重新标定 z 因子（否则会使用 held-out 数据）。
4. **密集 FIT 下的 η 采样收敛**（§5.1）：
   - 锚点 ≥ 1 / Mb 或 484 单元全链时，4 × 2000 仍未达到逐单元 R̂ < 1.01，旧模型同样如此。
   - 需要更好的 η 采样器，例如分块 / 预条件 elliptical slice，或对 η 做非中心化参数化。本轮未研究。
5. **两模型在 held-out 中的 90 % 覆盖率都偏低**（0.58–0.83），是与 diffusion 无关的已知问题（v2 / v3）。
6. **5–10 kb 尺度**：只有 v3 的合成证据，本轮未改变。
7. **数据角色**：全部 held-out 证据都是 external development validation，不是独立盲测。

---

## 7. 文件与复现

| 内容 | 文件 |
|---|---|
| 候选参数（不覆盖 v2） | `code/ccmp_params_v4_candidate.json` |
| 核心库 | `code/ccmp_v4_bounded.py`：`BoundedModel.cov_X` 是唯一的协方差对象，同时用于先验 / Matheron 采样、η 边际似然和条件协方差 |
| 单元测试（5 项，全部 PASS） | `code/test_ccmp_v4_bounded.py`，日志 `results/test_ccmp_v4_bounded.log` |
| 前向测量模型与统计 | `code/v4_forward.py` |
| 映射推导与网格 | `scripts/v4_01_mapping.py`、`scripts/v4_02_mapping_refine.py` → `results/v4_01_mapping.json`、`results/v4_02_mapping_refine.json` |
| 最小重标定（chr2） | `scripts/v4_03_calibrate.py` → `results/v4_03_calibration_chr2.json` |
| Task A | `scripts/v4_04_prior_stats.py` → `results/v4_04_prior_*.json` |
| Task B | `scripts/v4_05_long_chain.py`、`scripts/v4_06_chr2_exact.py` → `results/v4_05_long_chain.json`、`results/v4_06_chr2_exact.json` |
| Task C | `scripts/v4_07_conditional.py` → `results/v4_07_conditional.json` |
| Task D | `scripts/v4_08_ess.py`、`scripts/v4_09_heldout.py`（runner：`run_v4_09.sh`；held-out loci 由 `anchors()` 固定，跨运行一致）→ `results/v4_08_ess.json`、`results/v4_09_heldout_*.json` |
| 表、图、报告装配 | `scripts/v4_10_tables.py` → `results/report_tables.md`；`scripts/v4_11_figures.py` → `figures/`；`scripts/v4_12_assemble_report.py` → `final_report.md` |
| 配置与数据角色 | `config_v4.json` |
| 文件哈希 | `SHA256_v4.txt`（v4 全部文件）、包根目录 `SHA256SUMS.txt`；未随包发布的大型 checkpoint 见 `EXCLUDED_DERIVED_FILES.tsv`（含 SHA256 与再生成命令） |

**复现**：见 `README.md`。所有脚本的随机种子固定。held-out 的 trace 选取是嵌套的：较小的运行（B/E、预算检查）是 100-trace A/D 运行的配对子集。

**输入数据**：沿用 v1/v2，未新增数据。
- `results/std/*.npz`（v1 标准化 traces）；
- `v2/results/spline/*.npz`（V2 spline 与 500 kb A/B/U 标签）；
- `results/su2020/su_mixture_largescale.json`（Su 2020 genome-scale）。
