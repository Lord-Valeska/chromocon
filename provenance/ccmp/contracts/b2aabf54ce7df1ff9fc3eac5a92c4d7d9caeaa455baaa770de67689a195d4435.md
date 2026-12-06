# Chromocon 正式初始化合同 v1.0（2026-12-03 原位修订）

`OFFICIAL_INITIALIZATION_STATUS=ACTIVE_RESEARCH_PROTOCOL`  
`CCMP_DESIGN_STATUS=ADOPTED_ACTIVE_PRODUCTION_SPECIFICATION`  
`CCMP_POLYMER_CALIBRATION=V4_N_FROZEN`  
`CCMP_IMPLEMENTATION_STATUS=PENDING_PRODUCTION_INTEGRATION_VALIDATION`  
`P0_UNTESTED`  
`HIERARCHICAL_Q_QB_EM_COMPATIBILITY=BLOCKED`

唯一现行初始化规范：**Confined Conditional Multiscale Polymer Initialization (CCMP-v4-N) + Protected Multilevel SLP**。采纳依据是 R6I-C 的真实稀疏 LP 数值复现、R6I-D 的完整细胞 Level 1/2、R6I-E 的物理计算及最终合法几何回放。单细胞实验可用不等于生产管线已验收，更不等于独立测试或联合 EM 已通过。旧合同字节另行归档，不在正文中并列历史方案。数据、同源、QC、split、评价合同、Scientific Design 的科学目标不变。当前数据版本 `task1_iterative_detour_resplit_v1`（Dataset §7–8）；FIT SHA256 `6c2cae6872325f70a73c3c817e7807ed51901f36777e3da798afaee890a18259`。

## 1. 输入

28 个 active cell 以 `data/PGP1_Fibroblast/idr0101/official_paired_manifest_28cells.csv` 为准，SHA256 `732117bcdeef44059155684c8585ca61799015fc5c32496481b9e423b79cd6bc`。每个细胞的层数 `L` 取该清单，范围是 9–16，不是统一 12 层。

每个细胞有三份必须分开命名的量：

1. 冻结二值观测 `M_obs[z,row,col] ∈ {0,1}`。1 是原作者 segmentation 的核内。来源记录是清单里的 `seg_nucleus.tif`。R6F-B 已核对 28 个文件的取值都是 `{0,1}`，形状与该细胞的 masked DAPI 相同。
2. 强度观测 `D_obs`，即 R6A `masked_dapi.tif` 的原始 `uint16`。格点、数值和 R6A 工作配对保持不变。强度不是核空间的定义。
3. 计算支持 `M_N = P(M_obs)`。`P` 只做两件事：每个 z 切片独立 `binary_fill_holes`；在最低和最高非空层之外，各复制一层有效 XY 截面，物理距离 0.3 μm。不取最大连通域，不膨胀 XY，不用 FIT 或曲线改 mask，不外推 DAPI 强度。`M_N` 不是原作者 mask。

未来实现时单独预处理并冻结 `nuclear_support`，同一细胞、同一原始格点，同时保存 raw 与 processed 两版、原始 shape 和 padding 后的物理原点。训练读这份冻结派生，不直接打开原始 DAPI、hyb、ND2、全量 valid XYZ、旧 FIT-only 标签或 held-out。Dataset Contract 第8节已登记该派生输入；仅按其冻结定义使用。

FIT 仍是 `reports/task1/r5i_new_homolog_filter_step0/data/fit_xyz.parquet` 的 6528 行，以及无坐标的 `data/PGP1_Fibroblast/idr0101/official_clean_qc_homolog_labels.parquet`，SHA256 `bc5b3e4c0f736f998de75230464cf2ffec17331af08cc6c174e4fa289a87608f`。

held-out 1176 行只在 checkpoint、超参数和评价索引冻结之后，由评价进程按评价合同读取。训练不打开 `heldout_xyz.parquet`、`qc_rows.parquet`、`clean_valid_xyz.parquet`、`fit_labels.parquet`、`anchors_all.parquet` 或 `igs_discrete_points.csv`。

同源拷贝是全数据 QC 的 clean label，版本 `full_data_qc_clean_v1`。chrX 与 chrY 是单拷贝。不调用 `assign_inliers`，不删点，不用 held-out 坐标选拷贝。

完整的 DAPI 强度似然留在以后的联合模型里。初始化不新增、不拟合强度参数，也不从本项目删除强度模型。本轮的核几何只用 mask 派生的支持。CCMP 不读取 `D_obs` 来生成、优化或选择初始曲线；强度观测的登记和历史 QC 不等于初始化使用强度。

默认聚合物先验是第 6 节冻结的 CCMP-v4-N。群体 compartment 不进入初始化生成或 shape covariance。不在初始化中做完整 Hi-C contact map matching、JS、`Q_pop` 或 E/M。

## 2. 坐标

曲线坐标是连续的 `(x_um, y_um, z_um)`。FIT 观测本身是离散体素定位：

`dx = dy = 221.87/2048 = 0.1083349609375 μm`，`dz = 0.3 μm`。

TIFF 轴是 `(z, row, col)`。`x_um` 对应 row，`y_um` 对应 col，`z_um` 对应 layer。整数索引是 `ROUND_HALF_UP(value/step) - 1`。体素中心是 `(index + 1) * step`。不使用 `(index + 0.5) * step`，也不把整条曲线量化到格点。

这个对应来自作者 v1.02（commit `ae534c4b47c3897897a1bb498c6cde4f53b4c65d`）的 `MinimaMaxima3D.m` 第 262–263 行、`read_3d_tif.m` 第 4–8 行，以及 `process_cell.m` 第 360–362、385–386、476–481 行：`ind2sub` 的 1-based 第 1、2、3 维被写成表中称为 `x,y,z` 的列，TIFF 按矩阵原样保存。已发布 PGP1 坐标落在 1-based 下标乘上述步长的格点上。最终把像素表乘 0.3 μm 写成微米文件的脚本没有在 v1.02 中找到，该脚本仍是 `UNRESOLVED`。论文补充材料把 PGP1 体素写成 0.108 × 0.108 × 0.3 μm。代码里的散点图把 z 乘 0.4，那一行不是这批坐标的导出。

R6A 的 `selected_start_0based` 与 `direction` 是 `WORKING_SCORE_ARGMAX` 工作配对。完整继承，不搜索新的 z offset，不用 21 个历史 offset。它不是作者独立测得的物理原点。原点、offset、层数和 split 不改。

padding 后的数组必须单独记录 z 与 XY 的原点变换。这个记录不能改变原始 FIT XYZ。查询落在原始 TIFF 外时，不允许把坐标 clamp 到边缘后当成体内，也不允许返回常数 0。域外查询使用第5节的精确离散 EDT 延拓。padding 只增加可查询的域，不增加核内体素。

## 3. 层级曲线

46 条男性 hg38 clamped cubic。常染色体两条，chrX 与 chrY 各一条。完整 genomic domain。嵌套空间

`V0 ⊂ V1 ⊂ V2 ⊂ Vlocal`。

V0、V1、V2 的名义尺度约 2 Mb、1 Mb、500 kb，规则是 `model/hierarchical_spline.py` 的 `build_hierarchy(...).fine_knots`，算法 `full_genome_equal_subdivision_v1`。不使用研究版 knot constructor。

生产细系数是

`c500 = P2(P1 θ0 + U1 ξ1) + U2 ξ2`。

Vlocal 只存在于已经认证的 21 套异常 refinement spaces。它们的 knots、插入位点、`Ploc` 和 pivoted unit complement `Uloc` 来自 `research/polymer/fixed_space_certificate/evidence/states/`。局部曲线是

`cref = Ploc c500 + Uloc ξloc`。

没有认证空间的拷贝保持 `ξloc` 为空，曲线就是 `c500`。不在这 21 套之外为真实数据增加 knots，不用全局 SVD complement 或研究版 cen complement 代替 `Uloc`，也不把局部自由度永久冻结。其余短间隔 cluster 留在 V2，并单独报告密度和几何，不据此自动细化。

正式 relaxation 中 `θ0, ξ1, ξ2, ξloc` 都可以优化。checkpoint 必须能重载每一层系数、knots、`P/U` 以及 `Γ, Γ', Γ''`。没有 proper 的层级 `Q/q` 时，不把这次初始化写成后验或 E/M。`HIERARCHICAL_Q_QB_EM_COMPATIBILITY=BLOCKED`。

V2 的层级标量维数之和是 12062，三维系数是 36186。这是表示维度，不是已经认证的后验。Vlocal 的额外维数以各认证状态的实际 `Uloc` 为准。

## 4. 硬 FIT

对冻结拷贝上的每个锚点 `(h_i, g_i, r_i)`：

`Γ_{h_i}(g_i) = r_i`，

三个坐标都是等式。初始化不加入 z 方向的定位误差或软权重。

记最终控制点 `p_h` 与 FIT basis `A_h`，约束是 `A_h p_h = y_h`。SLP 直接用最终控制点、稀疏 FIT 等式及可逆层级映射，不构造稠密全细胞零空间。

每个外层优化状态，以及该状态内部试算出来、准备提交的曲线，都留在这个仿射空间里。双精度逐锚点最大绝对残差不得超过 `1e-6` μm。核支持、聚合物和其他项不能松弛、交换、重新分配同源或移动锚点。若同一拷贝、同一基因组位置的线性系统无解，记录 cell、染色体和点，停止该拷贝，不伪造可行解，不读 held-out。其余拷贝继续。

`ξ = 0` 只在该状态已经满足全部等式时使用。粗空间不够时使用层级自由度，不为了 `ξ = 0` 放松锚点。

### 4.1 Position–Contrast 与 Step0

Step0 是第7节完整受保护下降流程结束、通过第8节全部适用几何门的正式 checkpoint。内部 proposal、lifting 和未完成的 relaxation 分别记录，不冒充 Step0。

有 FIT 时，生产 V2 与局部 complement 满足

`A0 c500 + Aξ ξloc = y`。

`A0` 是生产 V2 在 FIT 位点的基。`Aξ = B_ref(g) Uloc`。`Q` 是 `null(Aξᵀ)` 的基；当 Aξ 无列时 Q=I（不能返回空矩阵）。相邻间隔小于 250 kb 的锚点组成 v3 cluster。聚合矩阵 `S` 保留普通锚点，并把每个 cluster 收成等权质心。压缩约束是

`S A0 c500 = S y`，`Qᵀ A0 c500 = Qᵀ y`。

合并冗余行后得到 `A_c c500 = y_c`。不可表示残差超过硬 FIT 容差时停止该拷贝。`W = A_c G⁻¹`，`v = W 1`，`H = W − v wᵀ`。在 `C_N` 的特征坐标中

`K_{y,a} = H K_η Hᵀ + λ_a v vᵀ`，`r_a = y_{c,a} − v μ_a`，

`log p(y_c|η) = −½ Σ_a [logdet K_{y,a} + r_aᵀ K_{y,a}⁻¹ r_a + m log(2π)]`。

二次项必须是残差二次型。不截断 long-range covariance。`η` 从该似然的后验抽取，再用同一个 `K_η`、`H`、`v` 和 `t ~ N(μ_N, C_N)` 做 Matheron：

`α = K_{y,a}^{-1}(y_{c,a} − Hz − vt)`；`z′ = z + K_η Hᵀ α`，`t′ = t + λ_a vᵀ α`，`X_a = J z′ + 1 t′`，`c500 = G⁻¹ X`。

这一步只保证压缩观测。完整曲线再解

`ξ* = argmin ½ tr(ξᵀ Hloc ξ)`，`Aξ ξ = y − A0 c500`，

`Hloc = Ulocᵀ (∫ B′ᵀ B′ dg) Uloc`。不加 coarse derivative 的交叉项。没有 Vlocal 时，压缩约束已经包含全部 FIT。最终逐坐标残差仍须 ≤ `1e-6` μm。不得先把 coarse 样本投影到全部原始 FIT，再把该投影当成条件样本。

无 FIT 时直接抽取 `η` 先验、centered shape 和细胞平移，并保存完整系数。核约束由第 7 节实施，不给平移再加截断分布。

正式接口分成条件准备、`η` 后验抽样、只满足压缩 FIT 的 coarse 样本，以及构造完整 FIT 曲线的 lifting。`K_y` 上 `1e-10` 或先验 Cholesky 上 `1e-12` 若被使用，只作为数值正则并登记其残差，不是已标定的观测噪声。无正则模型优先。

Step0 的构造顺序是：冻结 v4-N 与核矩；为该拷贝建立并通过诊断的 conditional reference ensemble；生成候选并按硬 FIT、`V_N`、`E_poly`、候选索引选择；再对整个细胞做第 7 节受保护下降。Reference 参数在 relaxation 之前冻结，不用优化后的曲线重估 envelope。

## 5. 核支持与连续场

M_obs、M_N、D_obs 分别命名、哈希、记录来源。M_N 严格按第1节构造；原始支持与计算支持的包含性单独报告。生产数组按原格点 `(z,row,col)`，上下外延后保留实际原点；两层零 padding 仅用于查询。格点值 `u_i=EDT(~M_N)_i−EDT(M_N)_i`，间距 `(dz,dx,dy)`。任意现有网格外整数格点 v 的值严格为 `min_{m∈M_N} ||v−m||₂`，以物理体素中心 KD-tree 精确查询（eps=0；最近前景可取表面体素）。对任意连续点取未经截断的 floor 格点及其八角点，三线性插值，解析分片梯度与同一函数一致。禁止 clamp、额外距离近似、常数返回或改变 mask。界面处用分片/单边梯度；最终真实值检查。

全局 Lipschitz 界：每轴相邻有符号格点的斜率最大值与1取最大，再取三轴平方和开方。padding 接缝两点均为外部距离，差不超过该轴步长；网格外同样成立。记录实际 L_x,L_y,L_z,L_u。u 是离散 EDT 的连续插值，不是真实核膜精确距离。保留独立 raw mask 与 processed mask FIT 审计；743/6528 原始 mask 外锚点是既有观测限制（最大体素中心距离2.335286693090947 μm），不删点、不移动、不膨胀核。重新核对全部 FIT 的 M_obs、M_N、u；误差来源未解决，外部固定锚点记录 `FIXED_ANCHOR_CONFLICT`，周围越界不是已证明不可避免。

## 6. CCMP-v4-N 聚合物与条件统计

默认 shape covariance 是 isotropic CCMP-v4-N。参数文件是 `research/polymer/v4/code/ccmp_params_v4_candidate.json`，SHA256 `54323d278441e5449d3c2697163eb7700be2878dcd87b7f29093cf6ba881c0f8`。正式计算使用该文件的原始浮点，不用舍入表代替。核形态不改变 S/M/T 的 shape covariance。不使用 M/T anisotropy、AB covariance、旧 increment scaling，也不使用 JSON 里的 `translation_tau0_sq_um2 = 25`。平移只有第 6.1 节的 `N(μ_N, C_N)`。

500 kb density units 覆盖完整 hg38 域，末端保留真实余长。它们与 spline knot spans 分开定义。在第 `j` 个 500 kb 单元上，`η` 取该单元的值。时间变换是

`τ_S(g) = ∫ exp[κ_S (η(u) − η0)] du`，

`τ_M(g) = w_U ∫ exp[κ_M (η(u) − η0)] du`。

`w_U`、`κ_S`、`κ_M` 和 `η0` 取 JSON 的 `wM.U`、`warp.kappa_S`、`warp.kappa_M` 和 `warp.eta0`。标量核是

`K_η(g,g′) = k_S(τ_S(g)−τ_S(g′)) + k_M(τ_M(g)−τ_M(g′)) + k_T(g−g′)`，

`k_j(d) = c_j exp[−(|d|/ℓ_j)^{α_j}]`，`(c, ℓ, α)` 是 JSON 的 `S`、`M`、`T`。空间协方差是 `K_η ⊗ I_3`。

`η_j = a + e_j`。`a = σ_a z_a`，`e_0 = σ_e z_0`，`e_j = φ e_{j−1} + σ_e √(1−φ²) z_j`。全部 `z` 独立标准正态。`σ_e` 是平稳标准差，不是新息标准差。`σ_e`、`φ`、`σ_a` 取 JSON 的 `eta` 字段。不重新拟合。

Position–Contrast 的 cluster、行约化和 ESS 使用生产纯函数 `model/ccmp/pc_helpers.py`。H¹ lifting 是几何 proposal，不是完整物理后验。

### 6.1 细胞平移与 centering

`μ_N` 和 `C_N` 由正式 `M_N` 的物理体素中心计算。只使用第 1 节的填洞和上下各一层延展，不改 mask。`G` 是生产 V2 的 Greville collocation。`λ` 是归一化的 spline 积分权重，`wᵀ = λᵀ G⁻¹`，`J = I − 1 wᵀ`。

`Z | η ~ N(0, K_η ⊗ I_3)`，`t ~ N(μ_N, C_N)`，二者独立。Greville 位置是 `X = JZ + 1 t`，因此

`K_X = (J K_η Jᵀ) ⊗ I_3 + (1 1ᵀ) ⊗ C_N`。

无锚点时从这三个先验直接生成完整系数。平移不再附加截断分布。

### 6.2 条件聚合物统计与局部弧长

统计窗口是不重叠的 500 kb、1 Mb 和 2 Mb 区间，从完整 genomic domain 的起点顺序划分，末端保留真实长度。积分边界先合并实际 spline knots 与这些窗口边界，再在每个共同面板上做 Gauss 积分。不得先积完整 knot span，再把节点权重划进别的窗口。零弧长是无效状态，不做 epsilon clamp。

500 kb 单元 `J` 上 `L_J = ∫_J ||Γ′|| dg`，`ρ_J = L_J / |J|`，`T_J = log ρ_J`。1 Mb 和 2 Mb 单元上 `f_J = ||Γ(b)−Γ(a)|| / L_J`。以下特征均在生产 V2 粗曲线上计算（Vlocal 用认证 P/U 可逆提取，不用简单截断系数）。完整特征向量包含全部三个窗口序列、`log ρ` 的方差和 lag-1 相关、两个 folding 尺度的均值和方差，以及

`R_g² = (1/G) ∫ ||Γ(g) − Γ̄||² dg`，`Γ̄ = (1/G) ∫ Γ dg`。

`R_g` 不使用 Greville 等权平均。每个特征由 reference bank 给出 `m_j = Q50`，`s_j⁻ = Q50−Q05`，`s_j⁺ = Q95−Q50`。偏差是

`d_j(t) = max[(m_j−t)/s_j⁻, (t−m_j)/s_j⁺, 0]`，`D_h = max_j d_j(T_{h j})`。

`b_h` 是 calibration bank 上 `D_h` 的 Q95。聚合物能量是

`E_poly = Σ_h (G_h / G_tot) [D_h / b_h − 1]_+²`。

不使用 `D−1` 变体，也不把某一次 closure 运行的 `b_h` 数值写死。Reference、calibration、verification 分别来自前三条通过诊断的链，第四条用于 proposal；无锚点用独立 prior draws。分位数稳定性、calibration 阈值的前后半差、验证覆盖率和 block-bootstrap 标准误是该 ensemble 的数值门。未通过时标记 `ENVELOPE_BLOCKED`，不用另一条染色体或固定 `η` 补齐。

局部区域不是异常锚点对的最小 knot span。`Ω_loc` 是所有非零 `Uloc` 行的 cubic 支撑 `[t_i, t_{i+4}]` 的并集，合并相交或相邻支撑后得到不重叠区间 `J`。候选选定后冻结

`L_500,J^ref` 为该候选粗曲线在 `J` 上的弧长，`L_poly,J^ref` 为合法 FIT polyline 下界。仅当 `B_ref Uloc` 在 `J` 的端点恒为零时，polyline 可以使用粗曲线端点加内部 FIT；否则只用内部锚点，不加硬端点约束。`L_ref,J = max(L_500,J^ref, L_poly,J^ref)`。进入 relaxation 后这些数保持不变。若粗端点随后移动，含端点的参考不再宣称是当前曲线的严格下界，它只是固定目标。

`E_J = [L_full,J / L_ref,J − 1]_+²`，`E_loc = Σ_J |J| E_J / Σ_J |J|`（分子与分母均跨全细胞全部认证 support；无 support 时为零）。零尺度侧是硬条件：s⁻=0 要求 T≥m，s⁺=0 要求 T≤m；不以 epsilon 替代。`E_loc` 在完整曲线上计算，不能靠增大粗参考长度来放宽目标。所有支撑同时受保护。

### 6.3 条件采样与 reference 数值门

四条独立 whitened ESS chains，每 sweep global→全部 local blocks→full-field；latent dim≤200 block32，否则64；burn200，retained600首次检查，之后每200检查，最多4000/chain。ArviZ rank-normalized split Rhat≤1.01，bulk/tail ESS≥400，覆盖 global、全部 η、七个真实 coarse summary（每链至少512个状态），非有限诊断不通过。继续原链并保存 RNG，不为诊断换种子。每拷贝1800秒为软资源检查点；生产整合不启动新采样，未来新拷贝预算在运行配置预注册，耗尽返回 ESS_BLOCKED，不降科学门。无 FIT 直接 prior。每 bank 512→1024→2048，reference 前后半分位数差除 Q95−Q05 后 p95≤0.20、max≤0.50；零尺度明确审计。calibration b 前后半相对差≤0.10；verification coverage∈[0.90,0.99]；1000次独立对三个 bank circular moving-block bootstrap，块长16/32/64取最大 coverage SD(ddof=1)≤0.02；无锚 iid bootstrap。不除 sqrt(1000)。保存全部特征、定义哈希、链及种子。旧合法 bank 缺 feature hash 时必须以存档布局、实际分位数/阈值及原8点定义复验，不伪造历史 hash。固定原 reference 标定，优化时用共同加密特征复核，不重新估 q/b。

每拷贝生成四条候选（有锚第四链四个不同 retained states，无锚四个 iid draws），种子由 SHA256(cell,chr,copy,purpose,index,20261127) 派生，已登记旧有效资产使用原生成 seed。硬 FIT/层级/finite gate 后以精确核场共同积分 V_h、E_poly、index 依次排序；不得用评价选择。各 J 的 L_ref、L_scale（初始完整弧长）采用连续弧长界冻结；长度下界与上界用 Bézier chord/control-polygon 递归求和，区间宽≤1e-6 μm。E_loc 采用真实长度区间；阈值比较用候选上界、cap 下界；相同支撑系数可按不变性证明通过。

## 7. Protected Multilevel SLP

唯一生产路径：最终控制点上的稀疏 full-row SLP（SciPy linprog / HiGHS dual simplex），按染色体分块，真实非线性统一提交验收。优先级 `hard FIT > continuous nuclear envelope > V_N > E_poly > E_loc > E_phys`。这是有限预算受保护下降，不声称严格词典序驻点、全局最优或 proper posterior。高层有合法 incumbent、完整访问且通过验收即可进低层，不以所有拷贝达到非凸 stationarity 为前提；阻断与无合法改进严格区分。

### 7.1 共同可行域

`V_N=(1/G_tot) Σ_h ∫ ([u_h]_+²+[u_h−0.3μm]_+²) dg`，`G_tot=Σ_h(t_last−t_first)` 由实际完整域长度计算。`b_h(g)=min_{所有已提交历史 j}[u(Γ_h^j(g))]_+`，初始 proposal 是第0个历史。每个候选满足 `u_new≤b_h`；不引入可购买 slack，不重置历史或累加容差。固定 FIT 冲突保留，Level1 主动恢复，不要求 V_N=0。所有层共用同一 outer origin A0 与 R=0.05 μm，`|p−A0|∞≤R/√3`；局部 trial 半径 r 从0.05减半至1e-4，盒是 incumbent 局部盒和 A0 外盒交集。实际最终控制点（包括 Vlocal）受限，partition of unity 保证曲线位移≤R。所有层级自由度允许改变。不得跨层重新发放位移预算。

### 7.2 连续证书及积分

初始约束点包含实际全部 knots、FIT、端点、≤250kb 面板4点 Gauss、近阈值及交换 witness；每次共同积分网格先合并 knots/FIT/必要统计窗口。安全筛选只使用 incumbent 局部盒的充分条件 `u(m)+L_u(D_I+r)≤0`，D_I 为 Bézier 控制点至中点最大距离；不可筛掉最终验收。所有历史各自调用单历史 certificate，再取上界最大（`u_new−min_j[u_j]_+=max_j(u_new−[u_j]_+)`）。每个单历史证书叶必须完整覆盖域。

同一 voxel cell 内，cubic Bézier C_i=(x_i,y_i,z_i)，九次 Bernstein 系数 `β_m=Σ_{i+j+k=m} binom(3,i)binom(3,j)binom(3,k)/binom(9,m)·u(x_i,y_j,z_k)`；混合坐标须在同一 cell。新旧各自分片多项式，`u_new−[u_old]_+=min(u_new,u_new−u_old)`，用两上界取 min。跨 voxel 用保守 Lipschitz 界或 de Casteljau 细分，不使用样点替代上界。浮点 margin、最多24层、每块最多8轮实际 exchange。无法证明则 unresolved；新点对所有历史重算，不用 trial 更新 b。显式末态检查必须含全部 knots/FIT/交换点/4、8、16 Gauss 节点；独立200001点密集复算是诊断与离散门，不替代连续证书。`f_out=∫1[u>0]dg/G_tot`，`f_deep=∫1[u>0.3]dg/G_tot`，用区间分类上下界、宽≤1e-4，不掩盖反弹。连续门≤1e-3 μm，显式及密集核残差≤1e-6 μm；FIT≤1e-6 μm，外盒超出≤1e-9 μm。

共同4/8/16阶 Gauss，针对误差大的面板确定性二分，最高24层。比较8/16（4/8作为诊断，若失败继续评估8/16），各目标绝对差预算≤2.5e-7（物理单位/无量纲分别），属 numerical convergence estimate；不能说严格积分误差证书。改变网格时在同一新定义重算上层冻结状态、incumbent、trial 与 cap，不通过更新预算掩盖退化。cap 容差≤1e-6，不叠加；弧长采用独立连续界。若不确定不能确认下降或 cap，先加密；耗尽返回 BLOCKED/UNRESOLVED。

### 7.3 统一下降与提交

主 LP：令 `s=.05/√3,z=δ/s,t≥|z|`；min `cᵀz+.001Σt`，c 为 s∇F 除 max(1e-12,||s∇F||∞)。行按 max(1e-12,row max abs) 归一。加原 FIT、真实核包络的线性化、全部上级 cap 的块线性化、共享及局部盒。LP 使用 highs-ds，primal/dual tolerance 1e-9，单 LP≤5秒；独立原数组及还原物理单位残差：primal≤1e-6、stationarity≤1e-5、dual/complementarity≤1e-6。对偶条件含变量界，非有限或 success flag 单独不通过。Level2a 用第7.4节 epigraph。主 LP 不可用或非线性违反：基于 trial 重新线性化所有真实违反/活跃的约束（含局部弧长、polymer、物理 cap），剩余盒内最小 L1 correction LP（最多2次/主 LP）；未修复则缩半径重新求解，不用拒绝一次就终止。连续 witness 加入实际工作行再求解，最多8轮 exchange；每块最多12次主 LP，r_min=1e-4。真实 cap 计算用最新全细胞状态，不用旧预算。预测基于总 δ（含 correction），Level1 GN、Level2a 线性化 feature 的真实 E_poly、其余 −∇F·δ；prediction>0，actual/prediction≥0.25；实际下降>max(5e-7,两状态8/16差之和)，Level1 另须 L_u max||δ||₂≥1e-3 μm。每一合法更新原子提交曲线、history、目标、配对缓存、版本及证据；失败绝不修改 live state。无合法更新须完成预算内 correction/retry 或有零目标/空可行方向证据，标 NO_LEGAL_UPDATE，不伪造驻点。超时/缺证据是 BLOCKED，不伪装无进展。旧回放不是生产求解入口。

对层 k，冻结层前 a_prev、层末 a_k，`B_k=F_k(a_k)+.001 max(0,F_k(a_prev)−F_k(a_k))`。保持这些几何快照以共同网格复算；下一层所有 trial 及提交都保护全部 cap。区间目标 cap 下界使用 `max(after_lo,.999 after_lo+.001 before_lo)`，候选上界比较。全细胞每个目标按实际分解重算其当前剩余预算，不允许 46 个独立候选事后拼接。所有数学函数和证书一致，无 weighted trading。

### 7.4 层级与固定调度

一次完整初始化外层（不另做200步）：chr1…chr22、X、Y，每拷贝0→1。Level1 两轮，每访问最多一次非微小合法更新，最小化 V_N，不保护低层。冻结 B_N。Level2a 一轮，P_h=ω_h[max(D_h/b_h−1,0)]²，ω_h=G_h/Gtot；P_h=0可记录 ZERO_OBJECTIVE。epigraph q≥0，各非零尺度侧 `(m−T_lin)/(s⁻ b_h)−1≤q`、`(T_lin−m)/(s⁺ b_h)−1≤q`，零尺度用硬侧；min `q/γ+.001Σt`，γ=max(1e-12,max_j||s∇T_j/(s_j^±b_h)||∞)。真实 E_poly 下降且 B_N 保护；freeze B_P。后续单块剩余 Q=B_P−Σ_{j≠h}P_j，Q<0不能解析则 block；D_max=b_h(1+sqrt(Q/ω_h))，所有 feature 用区间线性化，末态全局真实复算。

Level2b 对全部认证 support 一轮，最小化全细胞 E_loc，保 B_N/B_P。冻结 B_loc 及各 `Lcap_J=max(Lref_J,Lfull,J(A2b))` 的连续区间。Level3 额外保护每一 J 上限（相同系数不变性允许；否则上界≤cap下界），不是只保护平均弧长。粗参考不得移动重估。

Level3a 一轮全部46拷贝。`E_phys=Σ_h(E_bend(Γ500)+E_reg(Γ500))+E_steric(Γfull)`；g 用 Mb，W=2Mb，`E_bend=.05 W³∫||Γ500''||²dg`，`E_reg=.01 W/Δg Σ||Γ_{i+1}−2Γ_i+Γ_{i-1}||²`，等分 n=max(2,round(G/W))，Δg=G/n。steric 为 .1 倍合法无序配对的双积分，核 `exp(−||x−y||²/(2·.4²))`，3μm截断，同拷贝 |g−g′|<2Mb排除；不同拷贝不作基因组排除。权重 Mb；实际完整 knots及≤250kb面板。C++ 精确空间分箱，不近似配对、不存全距离矩阵；跨2Mb排除边界的同链面板沿真实 g′−g=2Mb 切分，替换原 mask 求积部分，梯度同区域计算。每次块更新重算全部受影响 intra/inter pair，按当前背景原子更新配对表；8/16 上三角逐 pair 绝对差之和≤2.5e-7，不能用总和差抵消；层末独立全量复算与 cache max abs≤1e-8。冻结 B_phys。Level3a 是最后优化层。没有 Vlocal 时 Level2b NOT_APPLICABLE。

## 8. 正式验收、运行入口与隔离

生产入口 `scripts/chromocon_initialize.py`，先执行 `model/ccmp/production/preflight.py`；具体运行配置、源哈希、数据/资产 registry 冻结；不得从历史报告目录动态加载可执行代码。历史研究只作为明示的只读证据/资产路径；联合 EM 引擎仍独立，当前不执行。cell002 已通过单细胞生产验收并获研究者认定为正式 Step0；后续细胞按研究者明确授权的运行清单逐个执行，复用已验证资产。当前第一批仅授权 fov007/cell010 和 fov007/cell012；无新 ESS、无其余25细胞执行授权。数值预算每 block≤90s，物理块≤75s，单 worker RSS≤2GiB，完整细胞≤120min，steric 前门≤10min；资源耗尽须保存合法 incumbent、标 PARTIAL/BLOCKED。预算属于预注册工程门，不保证所有细胞皆通过。其余25细胞的条件生成与初始化执行须另行授权。

Step0 需46条完整生产曲线、全部层级映射与实际 knots 可逆重载、全部 FIT/同源与输入哈希、全历史连续和离散证书、核比例区间、各层共同积分与 cap、每个 support 连续弧长、完整访问/适用层级终止证据、物理表独立复算、无缺字段/未解决阻断。合法 NO_LEGAL_UPDATE 与 ZERO_OBJECTIVE 允许，不要求非凸 stationarity；若仅完成较高层或资源不足则不是 Step0。全程 ledger 保存 proposal、每一 committed 历史及 cap anchor、LP 残差、真实指标、校正/重试/交换、缓存版本、资源、所有 rejected trial 的原因（不进入历史）。合同修订和试验几何采纳不代替生产测试。必须通过合成负对照：非法 FIT/核/累积容差、错误 knots、zero-scale、弧长超限、缺失 cap、过期全局预算、pair table 抵消、校正后真实 cap、失效提交/回滚、超时及内存。还需真实冻结候选回放（独立全量核与物理核验）和新统一入口的完整单细胞验证。

评价进程只在所有几何、参数、配置、种子、实际 knots、FIT mapping、代码和索引冻结后按 Evaluation Contract 打开 held-out。主指标 Z_QUANTIZATION_AWARE_DIRECT，Euclidean、未标注 mixture NLL、chrX/chrY 辅助；不能用 held-out 做选择、训练、pose、校准或修正。合法 partial 可冻结作 diagnostic，明确不是 Step0；证据类 ALL_DATA_QC_LABEL_CONDITIONED_DEVELOPMENT_VALIDATION；P0_UNTESTED。当前无独立强基线增量证明，初始化可用性不是重建优越性。初始化不含 DAPI intensity、群体 JS、Q_pop、E/M；其接口兼容性另行验证并授权。
