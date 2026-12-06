# Chromocon Scientific Design v2.0
## 面向真实空间重建的简化连续层级曲线 + IGS / 全强度 DAPI + 群体 Hi-C 分布匹配

**定案日期：2026-11-18｜性质：用户批准的 Round 5 起点／后续研究科学设计基线**  
**状态：`DESIGN_V2_0_RESEARCH_BASELINE=APPROVED`；`PRODUCTION_IMPLEMENTATION=NOT_YET_VALIDATED`；`P0_UNTESTED=YES`。**  
**建议仓库路径：`docs/Chromocon_Scientific_Design_v2.0_CN.md`。** 旧 v1.x 与历史 R0–R21 的报告、检查点保留为证据，不追溯修改。本设计替换旧版的**后续研究模型选择**，不自动修改 Official Initialization/Evaluation Contract 或任何生产实现。

> **资料边界：** 本设计根据本次用户明确决策、历史 v1.2/v1.3/v1.4 合约、B19/R16/R20/R21/SPM-R0/R1 报告及历史 DAPI 核边界研究制定。当前写作环境**无法直接打开仓库内三份 Official Contract 的完整原文**，只能核对以往报告提供的路径、哈希及部分约束。因此，在 Round 5 实施前，Agent 必须在原仓库逐条阅读、核对，并在唯一 `final_report.md` 写明完全一致、需适配及冲突点；本设计绝不冒充已完成正式合同审计。若合同中存在与本文实质矛盾的硬性约束，停止受影响的实跑模块并提交研究者裁决，不得自行改合同。

---

## 0. 唯一目标与历史教训

唯一优先目标：在同 donor、同 cell type 的 **PGP1f population Hi-C** 约束的共享群体构象分布下，使用各细胞自己的 **IGS 三维坐标 + 完整三维 DAPI intensity**，准确重建 **28 个细胞、46 条连续二倍体染色体**，尤其显著降低未参与重建的 Task 1 held-out XYZ 错误；在同等成像条件下证明 H+ 相对 H− 的独立增益。**没有训练用 FISH**；先前代码的 `fish_nll_rigid` 等历史命名仅表示 IGS 空间坐标似然，不能写成拥有额外 FISH 数据。held-out XYZ 只属于评估。

历史 R21（26 细胞可映射常染色体 direct 开发指标；不是新的独立盲测）：Step0 **3.0818 μm**、initial 3.4099 μm、H− 3.4565 μm、H+ 3.4590 μm。旧后验更新主导于 DAPI nuisance／pose；H+ 未证明优于 H−。必须先扭转 **比 Step0 差** 的失败，再判断 Hi-C。2–2.5 μm 仅可作为未来进取目标，不预设真实可达下界。

本轮不继续 SPM-R0 的正交 GP 残差 `W_perp`、不继续 SPM-R1 的 OI-E，不把更多后验 rank、自由 PSF、自由光度参数或更高 knot 密度当成默认解决办法。

## 1. 官方合同及优先级

1. **Official Initialization Contract v1.0**：`docs/contracts/Chromocon_Official_Initialization_Contract_v1.0.md`。历史报告中的 SHA256 `bd1f06145b5d4ec95691343fbdbabad19b3bae6164548d577cc6651e9c886c19`；Agent 到场重算。继承全域46条连续曲线、FIT-only 初始化、homolog/登记坐标、物理和边界的**已批准具体规则**，以及 V0≈2 Mb→V1≈1 Mb→V2≈500 kb 的全基因组分层。初始化合同不能被本设计中的概述悄悄改写。250/125 kb 仅保留未来接口，不在 Round 5 全域开启。
2. **Official Evaluation Contract v1.0**：`docs/contracts/Chromocon_Official_Evaluation_Contract_v1.0.md`。历史 SHA256 `01b93424785fc3fb6f2ae3d0bd719584cbf2ec1ed1b62af85d7ca3df83d1cdc9`。所有新算法实行**冻结前只读 FIT/成像、冻结后独立评估**；保持官方 direct、未标注混合、chrX 指标与合法 query mapping/pose；不得在训练中读取 held-out XYZ、据其配准、选同源、调整噪声或选参数。旧开发集可被重复评价，但不能称为 P0 盲测。评价合同有权解释指标，不能被本设计覆盖。
3. **Official PreEM Contract v1.0**：`docs/contracts/Chromocon_Official_PreEM_Contract_v1.0.md`，历史 SHA256 `99ed2981728267b5ef8c4e6d7c58c55db3099328c68fa807bfd6f80551f5e9d0`。**不默认继续作为 v2.0 的模型数学合同**：其 `q_B`、KL、变分 E 块、Hi-C conditional-multinomial / NLL 等历史模型专属条款应逐项列为 `NOT_APPLICABLE_TO_V2`, `REUSABLE_ENGINEERING_SAFETY`, 或 `CONFLICT_REQUIRES_OWNER`；其全28细胞、单份 bulk、数据分离、全体素、原子回滚、数值身份审计等通用安全条款，如不与 v2.0 冲突，应保留。不得以停用 PreEM 之名停用合法联合优化、防泄漏或原子回滚。
4. 若历史材料或生产文件出现不同坐标步长（尤其 DAPI 0.3 μm acquisition 对比 0.4 μm processed）、不同合同 SHA、或官方初始化与本设计分层的实质不一致，先明确来源，必要时按子模块停机，**不重配准来提高 XYZ 结果**。

## 2. 单细胞连续确定性曲线：保留层级，暂停概率 q_B

每个真实细胞 `c` 的整套46条曲线用独立层级系数表示：

\[
\Gamma_{c,h}(s) = B_{2,h}(s)\,T_h z_{c,h},\quad
z_{c,h}=(\theta_{0,c,h},\xi_{1,c,h},\xi_{2,c,h}).
\]

- 全 chr/full genomic domain 的 clamped cubic B-spline；`V0⊂V1⊂V2`，Boehm 嵌套和独立补空间，不退化为 beads；同源与 chrX/chrY 的真实拷贝数依官方初始化。
- 46 条每一条的 coarse/middle/fine 都可优化；initial 由 Official Initialization Contract 输出并冻结出处；不因单次训练失败擅自重建一套更好看的起点。
- **v2.0 当前主要研究臂：单细胞确定性曲线/MAP**，不训练高维 `q_B=N(m,(P_Q+ZᵀZ)^{-1})`，不新增 GP/随机厚度。IGS 的 homolog 不确定性仍在似然中软边缘化，不等于每个细胞全部 latent 必须为确定性标签。
- `Q_pop` **仍是真正的、归一化的共享群体曲线概率分布**，不能因为 `Γ_c` 是确定性的就退化为一份28细胞经验接触矩阵。作为最小可复用基线沿用已验证的高斯 `Q_φ=N(μ_Q,C_Q)`, `C_Q=K(τ)^{-1}+UUᵀ`（或仓库现行合法同族，先核算维度/SPD），不声称它已经具有 TAD/territory 表达的充分性。参数更新仍必须保留密度正规化、协方差非退化和合理物理尺度。
- 这个交替更新是 **joint MAP / block-coordinate optimization（不是标准 EM，也不是后验可信区间）**。未来若单曲线不可识别或不确定性影响 XYZ，须以独立证据决定恢复概率 E 步；不可把多个随机初始化冒充校准 posterior。

## 3. IGS：本项目唯一的基因组身份—空间坐标观测

训练观测记 `Y_{ci}=(s_{ci}, y_{ci}, metadata)`，有同源/序列匹配不确定性而**无额外 FISH**。保持原有合法、归一化的 homolog log-sum-exp：

\[
L_{IGS,c}=-\sum_{i\in FIT_c}\log\left[\sum_{h\in\mathcal H(s_i)}\pi_{ih}\,\mathcal N_3\big(y_{ci};\,R_c\Gamma_{c,h}(s_i)+t_c,\Sigma_{IGS}\big)\right].
\]

`R_c,t_c` 均遵循 official registration；图像与 IGS 共享真实实验室帧。不使用 evaluation XYZ 选择同源、配准或训练。初版尽量只有一个有来源的共享 IGS 定位噪声尺度（或仪器确定的各轴误差），不允许各细胞随残差自由放大 `σ_IGS`。坐标、同源、false mapping 不应被一个毫无依据的自由背景 mixture 解释掉。若缺独立标定，明确 `WORKING_IGS_NOISE_UNCALIBRATED`，可以在统一目标中受约束联估、或研究独立的 FIT-only 标定；绝不从半成品几何中拟合后永久冻结。

## 4. DAPI：**全三维强度是必需的优化观测**

输入完整真实 DAPI stack（遵守实际 ROI/FOV/spacing）；不是 mask-only，不是 optional，也不是末尾 post-hoc 指标。与46条曲线相同的 bp 长度质量测度形成 spatial density：

\[
\rho_{\Gamma_c}(x)=\sum_h\int_{\mathrm{dom}(h)}
 k_{occ}(x-\Gamma_{c,h}(s))\,ds_{Mb},\quad
\hat I_{c,v}=b_c+a_c\,{1\over |V_v|}\int_{V_v}
 (P_{PSF}*\rho_{\Gamma_c})(x)\,dx.
\]

`k_occ` 的物理含义必须与数值 anti-alias 和光学 PSF 分开；不能任意叠三次 blur。`ds_Mb` 的质量、ROI 内外质量账、voxel integrated vs mean ADU、原 TIFF (z,row,col) 和物理坐标都必须正确。可用生产中经过验证的 `pointwise_dapi` 实现做最小 v2.0 基线，但对体素积分近似及分辨率误差须保留透明审计。DAPI loss `L_D(I_c|Γ_c,η_D)` **完整覆盖核内亮／中／暗、核边界及合法 halo**，不得只优化核内/暗区、只画图，或通过 ROI 重新归一化把曲线移出核外。

### 4.1 极简 nuisance（不是舍弃 intensity）

- 固定已从**独立成像元数据**测得的光学/数值 kernel、物理像素大小与坐标变换；未标定必须标 `UNCALIBRATED_WORKING_VALUE`，不得称真实 PSF。原则上不开放 per-cell 自由 PSF、自由 blur、Z-slice gain、可学习空间形变。
- DAPI photometric gain/background 至多一个受约束的细胞级线性转换；有独立成像标定时直接使用，无外部标定时**在同一个联合目标中**带正规化/可辨约束地解析消元或低维更新，绝不从尚未完成曲线拟合后永久冻结；不能逐体素/逐 z 自由拟合。完整亮／暗强度必须仍能对曲线产生梯度。
- 仅一种明确、记录单位与是否独立标定的 DAPI intensity residual noise（不能与以 μm 计的 IGS localization σ 生硬合成一个标量）；相机 raw ADU 非 Poisson photon counts，不可无标定就宣称完全正确的 Poisson likelihood。
- `δz`/poses 只用于处理真实坐标注册不确定性；已登记且有实测依据时不可任意开放。若 IGS–DAPI 的原点本身未识别，标 BLOCKED/部分可信，不能让自由 offset 吞掉几何误差。

### 4.2 **不可删除的最新核边界/可行性约束**

依据历次已研究的 3D support/SDF 和可行 DAPI density transport 机制，且以 Official Initialization Contract 在仓库中核对后的**最新有效具体实现**为优先：

1. 从登记的**完整3D DAPI** 得到合法 nuclear support 与 SDF（`SDF>0` 定义为真实空间核外）。支持可靠内部、边界不确定带与外部；不能把弱亮核层错误截掉，不因新的拟合结果反复改 mask/SDF 以求更好分数。mask 从同一 DAPI 得到，作为几何可行性约束而不是第二个独立图像 likelihood。
2. SDF 必须约束 **pre-PSF 的46条连续染色体曲线 bp 加权质量**，不是约束卷积后图像亮度；PSF halo 位于 mask 外不代表曲线出核。
3. 逐细胞计算并守住 `f_out = ∫1{SDF(Γ(s))>0}ds /∫ds` 和 `f_deep=∫1{SDF(Γ(s))>0.3 μm}ds /∫ds` 的不恶化门（仅容许由独立求积/分割可信度确定的微小容差）；兼顾边界带的不确定性。优先**不增加**任何真实核外质量，尤其不能让深度核外份额扩大。若 parent 本来出核，先单独做 geometry feasibility repair 并记账；不得把 repair 当成 DAPI intensity 的独立预测增益。
4. 使用 SDF near-boundary active-set / smooth exceedance + trust-region + 真实候选 step 复验；可以沿边界切向搬运质量，**不能**只是点级 radial clip、单纯增大 SDF penalty、掩盖核外细胞、或者把已核验的 fit IGS 强行压回错 mask。必要时自适应加密 spline spans/Gauss 验证连续路径，而非只检查少量采样点。
5. 被接受更新必须同时不恶化 IGS/物理/核外安全门；对每条 homolog 检查弧长与异常局部速度、steric/自相交风险。若 SDF mask 与可信 IGS 冲突，标注册/分割冲突，不能更改 held-out、放宽门或硬逼所有点零越界。

从原 DAPI intensity 派生的核边界是**安全/可行性信息**，不是两次独立观测计权。对所有28细胞，必须输出 SDF>0、SDF>0.3 μm 的 pre-PSF mass fractions、max/protected-exceedance、low/mid/high voxels residual、ROI mass ledger、同源/copy 异常，并在每个被接受步后重新核验。

## 5. Hi-C：v1.4 的 **population normalized cis/trans JS** 是 v2.0 唯一主目标

Hi-C 输入唯一来自同 donor、同 cell type 的 PGP1f mega population Hi-C；不是细胞自身 Hi-C。H− 完全没有这一项；H+ 在**共享 Q_pop 上只计算一次**：

\[
\boxed{L_H^{v2.0}=\rho_C JS\big(\hat P_C,P_C(Q_\phi,\sigma_H)\big)
+\rho_T JS\big(\hat P_T,P_T(Q_\phi,\sigma_H)\big).}
\]

- cis/trans 各自合法配对域、unique aggregation、正确 unphased homolog weight、`P_C,P_T` 是 **Q ensemble 下 contact kernel 的期望之后归一化**，不是 `K(E_Q Γ_i,E_Q Γ_j)`，也不是28个单细胞经验 contact 直方图。JS 比较的是归一化接触形状，对整体 depth 缩放不敏感；使用原观测权重并不等于宣称 counts 全独立。
- v1.2/v1.4 的 `ρ_C=ρ_T=10^9` 曾作为**未校准的机制压力**；v2.0 不可把它冒称可信统计权重，也不得为了 XYZ 而随意 sweep ρ。Round 5 应先核对官方历史数值协议并锁定唯一有解释的主压力/归一化尺度（若不能统计校准，明确标为 `WORKING_JS_WEIGHT_UNCALIBRATED`，可用历史值仅做标注 stress-control，而不能科学采纳）。
- 历史从 v1.1 conditional multinomial 到 v1.2 JS，再在 R15–R20 回到 conditional multinomial `NLL`。NLL 是 `−Σ y_i log p_Q(i)`（在归一化群内），本质是 `N·KL(\hat p\Vert p_Q)` 加常数；它也是分布拟合，但对跨模态梯度按 read depth 放大。**v2.0 主线明确选择 JS**；R5 的只读历史审计必须回答何时、谁/哪份设计授权、为何切换、R20 的数值是否真实对应该公式，不能把 NLL 偷偷混回训练。
- Hi-C contact width `σ_H` 与 Q 尺度可能互相补偿。若缺独立标定，允许一个有边界、有记录的**全局** `σ_H` 在同一统一目标 M 块更新并单独报告贡献；不允许先拟合半成品几何再冻结，也不允许在不同 Hi-C 分辨率各给自由宽度来增益作弊。冻结宽度只能作为标注清楚的诊断反事实。

### 5.1 分辨率策略：1 Mb 现行主尺度，100 kb 是分阶段结构目标

- 现行既有主域从250 kb合法 bins 聚合为 **1 Mb**，含全部有效 trans 和 cis separation≥2 coarse bins；历史核对 `4,079,850` 合法 pairs（需 Agent 现场复核）；**不是在5 kb bins 上直接训练**。
- Round 5 的第一次完整28细胞 H+/H− 联合更新保留这套1 Mb JS，优先确认 **chromosome-scale / territory-associated 联系与较长程 cis** 是否通过 Q 传播到单细胞重建；bulk trans 只能提供群体接触组织，不自动决定某细胞内绝对 territory 坐标。
- **100 kb cis**（较大 domain/TAD insulation）设为下一道明确受控的研究接口，不在同一次首轮真实联合实验里擅自同时开启。先只读审计原始5 kb/现行250 kb→100 kb 数据覆盖、sparsity/visibility、2 Mb 以内局部/中距域、连续500 kb spline 对100 kb结构特征的可表达性。未来若增加，只用与1 Mb 主目标**原始 contact events 不重叠**的 cis 距离域（如100 kb级近/中距 cis vs1 Mb较长程 cis/trans）或严格的条件层级分解，避免同一 reads 重复计权。100 kb 不等于每个精细 TAD/loop 已可由500 kb spline恢复。

## 6. v2.0 的单一共享联合目标与更新语义

给定注册/公共坐标系、适当归一化群体密度，研究用的联合目标（具体 weights、正规化、约束由 R5 审计锁定）为：

\[
\boxed{\begin{aligned}
J^{(a)}(\{z_c\},\phi,\eta) =
&\sum_{c=1}^{28}\Big[L_{IGS,c}(z_c,\eta_I)+L_{DAPI,c}(z_c,\eta_D)
+E_{physics,c}(z_c)-\log Q_\phi(z_c)\Big]\\
&+R_Q(\phi)+R_{obs}(\eta)
+{\bf 1}_{a=H+} L_H^{JS}(Q_\phi,\sigma_H),
\end{aligned}}
\]

其中 `−log Q` 只在**合法共有 canonical gauge** 下评价，同源 label-swap 与 pose 处理必须与初始化合同一致；不合法的配准不能偷偷假装共有统计空间。`R_Q` 必须防止 MAP 联合拟合中 Q 协方差收缩导致密度无界，不能随意创造未标定大惩罚；继承有意义的物理/结构正则并检查尺度、SPD、Gaussian logdet。上述公式定义 v2.0 **联合 MAP 研究工作目标**，其成像 noise 与图像 working discrepancy 并不自动等于完全校准的生成似然。

- 固定共享 Q，28个细胞的 `z_c` 及许可的少量 nuisance 在 E-like 几何块联合/可分块优化，IGS + **全强度 DAPI** 同时起作用，SDF/物理是 update acceptance 的不可违反门。
- 固定所有28条完整曲线，在 M-like 群体块更新 **同一个 Q**（以及经许可的 global `σ_H`），H+ 的 JS 一次；H− 的其他机制完全相同。完成 **E1→M1→E2**，在新 Q 下 E2 必须真实重新优化几何并确认 M→E 效应。
- 这不是标准 EM。不能先从未完成重建拟合 Q/Hi-C observation nuisance 后永久冻结重用；不能只 M 步拟合 bulk JS 而 E 步 Q 无影响。不得对单细胞重复加入 bulk JS。
- 可以在独立的安全 shadow 状态中作受控计算、原子提交/回滚；评估前冻结预测和代码，评估文件绝不反向参与重建。

## 7. 评估、止损与下一次研究

**Primary science:** Official Evaluation Contract 规定的开发集 cell-balanced non-oracle autosome direct XYZ；R21 Step0 3.0818 μm、initial 3.4099、H− 3.4565、H+ 3.4590 仅作历史 benchmark，绝不可混用不同 role/registration。H− 首先必须证明不再劣于 Step0，进一步追求有证据的改善；H+ 必须在完全匹配成像和初始化下进一步优于 H−。每次改损失/算法需新冻结预测后由独立 evaluator 做 real held-out（否则 `SPATIAL_EVAL_BLOCKED`，不可声称成功）。报告按每 cell、anchor proximity、autosome unlabeled/chrX 分层、配对 cell bootstrap。对 deterministic MAP 没有校准 posterior predictive NLL/coverage 时明确 `NOT_AVAILABLE_MAP`, 不能编造。

**必需辅助证据：** (a) 每细胞 FIT IGS 不被忽略或通过σ膨胀改善；(b) 全35层/全 ROI DAPI intensity 在核内明暗和真实背景中持续改善，无质量丢失作弊；(c) SDF>0与>0.3核外 bp fractions 不恶化，防止跑出细胞核；(d) 46条局部速度、弧长、steric不过度退化；(e) Q 的 Hi-C-induced 结构变化经 E2 产生实际 canonical/lab XYZ 信号，而非 `σ_H`、pose 或 gain 驱动；(f) `JS_C/JS_T` 指标有意义且归一化身份合规。

**明确 STOP / PIVOT：** 若 DAPI intensity 与原登记的 nuclear support / IGS 存在不可辨或不可兼容冲突，记录证据并停止错误地几何作弊；若 H− 依然比 Step0 差，先修复几何／观测，不直接加入100 kb复杂度；若 H− 有提升、H+仍无效，则优先研究 Q 的跨位点相关结构及 JS 的可辨识性，而不是盲增 GP/knot/rank。历史反复使用的开发集不是独立 P0；`P0_UNTESTED` 保持。

**范围边界：** v2.0 是今后 Chromocon 的批准研究起点；任何实质改变曲线表示、nuisance、DAPI forward、Hi-C 目标或后验家族，必须提交新研究者批准的版本/变更，而不能由 Agent 仅凭一次模型内 loss 降低悄悄写成 v2.1。

## 8. 主要历史依据（供 Round 5 Agent 原位核验）

- 官方三合同：`docs/contracts/Chromocon_Official_Initialization_Contract_v1.0.md`、`Chromocon_Official_Evaluation_Contract_v1.0.md`、`Chromocon_Official_PreEM_Contract_v1.0.md`（上述历史 SHA）。
- v1.4 General Research Contract（2026-11-01）：必须同 cell IGS/DAPI（完整体积）；Hi-C 只在共享 `Q_pop` 上一次，并且 v1.2 cis/trans compositional JS。
- v1.3/B19：`Q=N(μ,K(τ)^{-1}+UUᵀ)`、`q_B` 历史 rank≤64、1 Mb H+ 两个 JS、原始强度 DAPI 完整体素。
- R15→R16：conditional multinomial `L_H^{CM}=−∑y_i log a_i+N log∑a_i`，后来 R20C/R21 使用 NLL 分解。
- R21：后验几乎未收缩，DAPI nuisance 主导，H+ XYZ 未提高；SPM-R0/R1 负结果不自动否定未来空间概率模型。
- Round2D/2I：全3D DAPI 原强度、可信核支持、pre-PSF `SDF>0`, `SDF>0.3` 的 genome-mass non-worsening、可行 DAPI density transport；后续 Official Initialization 的具体有效实现优先。

---

**签发声明：** 本设计用于 Round 5 起及后续研究的 model-level 科学起点。确切执行仍须通过官方合同的现场逐项核验；官方合同原文未在本次写作环境中被直接查阅，不可将该核验写成已完成。 
