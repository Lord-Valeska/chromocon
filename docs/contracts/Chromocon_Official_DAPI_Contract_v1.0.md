# Chromocon Official DAPI Contract v1.0

**状态：LOCKED_BASELINE_NOT_RECONSTRUCTION_VALIDATED（用户批准安装后生效）**  
冻结依据：D1B、D2A/B/C、D3A/B、D4 系列、D5A/A2/B；基准源码 HEAD `ed2e6cde56d2db9234a409fbe3e6a2b6f09074e6`。  
正式位置：`docs/contracts/Chromocon_Official_DAPI_Contract_v1.0.md`。  
正式模块：`model/dapi/`；正式测试：`tests/dapi/`；研究证据：`research/dapi/contract_v1_evidence/`。本安装候选在完整 CPU/GPU 迁移验收通过后发布。

## 1. Scope and precedence

1. DAPI 是最终 Chromocon 单细胞重建的强制观测，与 IGS 和未来的 population Hi-C 互补。不得无授权省略、替换成仅核边界约束或用预测 DAPI 代替真实观测。
2. 本合同冻结当前可复现的 observation baseline、参考实现与科学证据边界，不宣称 DAPI 独立重建成功，不证明其 added value，不授予 E/M 权限，不改变正式 CCMP release（CLOSED, `em=false`, `authorized_cells=[]`），P0_UNTESTED。
3. 上游 Dataset / Initialization / Evaluation / Model Implementation Verification / PreEM 合同继续生效。28 个 PGP1 fibroblast cells，22 对常染色体及单拷贝 X/Y，共46条连续 cubic B-spline，V0≈2 Mb、V1≈1 Mb、V2≈500 kb，冻结 Vlocal 映射。沿用原 full-valid QC homolog labels，6528 FIT 位点与固定开发评价，不进行 FIT-only 同源重分配。IGS localization error/soft FIT 后移，当前禁止擅自引入。
4. 正式合同中的科学定义与下述工作参数不得在后续 H 轮静默改变。若将来确需研究替代 likelihood、权重、尺度或推断算法，须有独立数学定义、预注册验证及用户批准；先作为候选，经过验收才修订合同。历史研究结果永不改写。本合同发布正式 DAPI 观测模块，不改变 CCMP release、不发布新的联合推断引擎、不产生 Git commit。

## 2. Observation assets, units, geometry

- 以正式 paired manifest、原始 stain DAPI、seg_nucleus、masked DAPI、固定 cell identity、source slice range 与 D2A evidence 中的 M2 similarity transform 为唯一现行成像输入。将 D2A 的 `a_cell_integrity.csv`、`b_transform_comparison.csv` 和 D1 image identity 表以原字节封装至 `model/dapi/assets/`；保留原历史证据。`model/dapi/calibration.py:load_cell` 验证 source slice × mask 等于 masked image、dtype、形状、掩膜、体素统计与哈希。禁止将 mask 外的零作为实测强度，禁止利用评价 XYZ 做配准。
- 原始像素标定 `dx=dy=221.87/2048 μm`、`dz=0.3 μm`；不改用舍入近似。M2 变换（sv1, rot_deg, ty, tx, az, cz）及源栈切片偏移使用原 D2A 的坐标约定和实际参数，禁止重新估计。源坐标、processed 坐标、物理坐标及 z/r/c index 顺序按原实现。
- 记 `C_h` 为第 h 拷贝的控制点，`Γ_h(g)=B_h(g)C_h`，真实 bp knots。发射按 genomic mass `dg/10^6`（Mb）积分，单位发射率为1，不按几何弧长积分，不通过调整 contour density 改变 DNA 总质量。全部46拷贝总质量 5963.271308 Mb。Vlocal 使用真实完整曲线，不与 coarse 路径重复计质量。

## 3. Frozen forward model

设固定几何变换 `A,t`，raw render 为

$$I_{raw}(C)=\sum_{h=1}^{46}\int_{\mathcal G_h} K_{eff}(\cdot-A\Gamma_h(g)-t)\,dg_{Mb}.$$

$$ f(C)=R_V W I_{raw}(C). $$

`W` 为原 trilinear warp；`R_V` 取 observation mask 与 raw-valid 的交集，域 V 对所有比较构象固定。裁剪外发射中心若核支撑覆盖 raw 子网格，仍计其有效贡献，不按中心裁剪，不做裁剪质量补偿。原 raw 横向像素面积积分、轴向焦面点采样保持。

### 3.1 Kernel and calibration

| Quantity | Frozen value | Evidence status |
|---|---:|---|
| Strict optical lateral sigma | 0.1762 μm | D1B independent bead calibration; not nuclear-depth PSF identification |
| Strict optical axial sigma | 0.4102 μm | same |
| Isotropic unresolved emission width | 0.15 μm | WORKING_ASSUMPTION; PGP1 width NOT_IDENTIFIED |
| Raw xy spacing | 221.87/2048 μm | original calibration convention |
| Raw z spacing | 0.3 μm | original convention |
| Taper | original C² 6–8 sigma | exact source-defined combined kernel |

组合核先在 raw-index 坐标合并 Gaussian widths，再施加原 C² taper；并非两个分别截断核的精确卷积。对实际 M2 变换，令 `s=sv1`、`a_z=az`，则 `sigma_xy_index=hypot(.1762/dx,s*.15/dx)`、`sigma_z_index=hypot(.4102/dz,a_z*.15/dz)`，同时保留原 affine/Gram 一致性检验。禁止把 D2C 外部 tracing Rg 直接作为发射 sigma，禁止把 revised optical 核、宽度扫描或空间平滑变成默认核。绝对横向标定、核内深度 PSF、long-range halo、作者完整处理机制未全识别，记录 UNKNOWN，不以几何拟合反向伪标定。

## 4. FULL profiled discrepancy

对固定 V 上的观测 ADU 向量 y，n=|V|，`s_y²=mean((y-mean(y))²)>0`，每细胞求解

$$D_{FULL}(C)=\min_{a,b\ge 0}\frac{\|a f(C)+b\mathbf1-y\|_2^2}{2n s_y^2}.$$

`a` 是全局 nonnegative gain，`b` 是常数 nonnegative offset；每次新构象重新 profile。`s_y²` 是观测强度方差尺度，不是独立测得的 noise variance；D 是 dimensionless discrepancy，尚不是 calibrated negative log likelihood。体素不假定独立，offset 不解释成真实背景比例。

必须采用 D3B exact-tie profile 实现：比较 alpha=0、origin、b=0、interior 的合法候选 SSE，精确最小；严格相等时以上顺序优先；不使用旧 D3A 近似 tie。非可识别 gain 规则（zero prediction 或 scaled variance ≤1e-14 × scaled second moment）返回 NONIDENTIFIED_GAIN，不宣称梯度；ZERO_GAIN 合法分支梯度零，不强行正增益。合法非退化 profile 的 envelope 为

$$\nabla_C D=J_f(C)^\top\frac{a(af+b\mathbf 1-y)}{n s_y^2}.$$

V 外 envelope 精确零。使用原 warp transpose、离散 quadrature adjoint 及 B-spline chain rule。不得用不同 discretization 的梯度替代 forward 的伴随。常数模型 D=.5（非负观测且方差非零）。FULL 是现行默认；CONTRAST（逐有效 z 层去均值、非负斜率及层内归一）仅保留为历史诊断，并非 FULL 的默认替代。固定 Step0 gain/background、额外 smoothing、改噪声模型、改变发射权重等均未授权。

## 5. Production implementation and API

唯一正式 DAPI 入口为 `from model.dapi import DAPIObservation`；正式模型独立于 `research/`、历史运行 ZIP、Hi-C、CCMP 优化器与 E/M。`config.py` 冻结参数；`calibration.py` 从正式 paired manifest 与复制到 `model/dapi/assets/` 的三份校准/身份表加载真实观测，核验原始图像、mask 和 frozen Step0 registry。三份表原字节与迁移来源一致，禁止重新估计。`geometry.py`、`adjoint.py`、`quadrature.py`、`profile.py`、`kernel.py`、`smooth.cpp`、`gpu/` 封装原 D2A/D2B/D3B/D4D3/E2 已验收算子；CPU 共享库由相同 C++ 源码及编译参数在进程私有临时目录构建，不写入仓库。GPU 仍采用独立进程的 FP64 CUDA stencil、CSR basis 和 warp 及转置，无静默 CPU fallback。`source_provenance.json` 记录迁移源码的实际归档成员及哈希。历史代码只在迁移数值对照中调用，不是正式模块运行依赖。

```python
from model.dapi import DAPIObservation
with DAPIObservation.from_cell(repo_root, cell_id, backend="cpu") as obs:
    p = [c["coeff"].copy() for c in obs.copies]
    image = obs.forward(p, order=8)
    result = obs.value_and_grad(p)
```

`p` 为按 frozen `COPY_NAMES` 顺序的46个完整 XYZ 控制点数组，真实 bp knots 固定；Vlocal 使用完整曲线。`from_cell(..., center=p)` 显式重新构建共同积分中心；在一个对象内比较的构象共享 GL4/8 面板及有效图像域，最大控制点欧氏位移≤0.15 μm，**这是共同积分计划适用半径，不是累计位移限制**。`forward` 及 `evaluate_order` 是单阶算子（不自行声称 quadrature 收敛）；`value_and_grad` 同时检查 GL4/8 raw/image relative L1≤1e-5、D absolute gap≤1e-6、gradient relative L2≤1e-5，返回 GL8。原非负 profile KKT≤1e-10 与 NONIDENTIFIED_GAIN 拒绝、ZERO_GAIN 零梯度保留。输出含 raw、processed image、固定 observed/valid mask、capture、D、gain、offset、profile 与每条染色体的控制点梯度。不将图像外零当作观测；不附加物理梯度或 loss 权重。FULL-only 模块不依赖 CONTRAST 可辨识性诊断；历史 CONTRAST、分层残差和优化器留在 research。原优化的 capture≥.5、FIT、CCMP、长度及证书验收属于调用方，模块返回 capture 而不宣称构象可行。此处不安装新推断算法。

GPU 仅允许经资源调度授权的物理4–6；7保留 GeneCoDy，0–3禁止。`backend="gpu"` 需要调用方持有原 GPU 锁并按 UUID 绑定可见设备、指定 `gpu_log`（新文件）。不得自行申请 GPU 或变更环境。使用 context manager/close 释放 worker；单实例串行调用，不承诺线程安全。迁移安装前进行真实2细胞、3个冻结构象（含 Vlocal Step0 与 D5B 已保存合法候选）、GL4/8 新旧 CPU/GPU parity，沿用 E2 及后续数值门，不进行新重建。安装仅授权数值复验，不授权 E/M 或空间推断实验；不读取 held-out XYZ。长期内存问题不在本次解决范围。验收通过后从仓库外启动安装后正式 import 测试，验证 `model/dapi` 无历史研究运行依赖。

## 6. Physical constraints and historical objective

原 CCMP 是独立上游物理合同，不得为了改善 DAPI 擅改。当前研究的可行构象使用 Hard FIT `B_FIT(C−C0)=0`，FIT residual≤1e−6 μm；原 N/P/L/F caps、固定 nuclear history envelope `min_j [u(Γ_h^(j)(g))]_+`、continuous Bernstein certificate、zero-scale、reference bank、local arc caps 及 Vlocal 保护不变。逐拷贝 Step0 弧长保持是当前研究约束；Vlocal coarse 路径和实际完整路径各自约束，原共同积分求解残差（SOLVE_TOL）≤1e−7 μm、包含积分差异的估计残差（LENGTH_TOL）≤1e−4 μm。不能让历史包络随新接受构象自行收缩；不以密集采样代替连续证书。不设累计 displacement cap；旧 E3C 放宽保护及系统性长度收缩不得复用。

历史可复现实验目标（不是最终 joint inference 的强制权重）：

$$J_{phys}=E_N/0.09+E_S^{smooth}/3526.686950778302+E_B/51621.61044611866,$$
$$J_{FULL}=J_{phys}+2D_{FULL}.$$

P/L 是硬保护而非额外历史 penalty。原 hard-cutoff steric cap 保留独立冻结网格（2 Mb genomic exclusion，3 μm spatial cutoff）；smooth steric 只用于工作目标。BATCH4 + full-coordinate L1 restoration + working set 是已验证的参考算法，不是未来唯一优化器。R3 的原 correction 已是搜索坐标 L1，不是继续下降科学目标。当前长程内存高水位问题尚未解决（12 GiB per process、64 GiB group RSS，3C 中断，不自行增加）。DAPI-only 是诊断，不是已批准的独立重建目标。

## 7. Evidence and scientific limitations

- D1B/D2C：strict optical 作为冻结基线；PGP1 emission width 未识别。D2A/B/D3A/B：forward、离散伴随、exact profile 数值验收通过，不等同空间正确性。D3B 单细胞 strict+.15 的 D=.47428094、R²=.05143812、offset/mean(y)=.925699、轴向层均值残差占54.66%，FIT-only gradient norm ratio=.977039；不推广为全 CCMP 可行域。
- E3C：较松保护下出现系统性 contour shrink 和空间精度未改善，路线否决。R3R1：237/417 accepted，三细胞纳米级改善；3A：nuclear 增量38×（warm migration），hard cap 1.57× 未达2×，history 无明显加速。3B：BATCH4 218/278 accepted（LEGACY 184/278），约1.50×相对SEQ，三细胞 Step0 Z-aware 1.4117373061 μm、BATCH4 1.4121107088 μm。工程验收通过，不是重建成功。
- 3C FULL-only 初次 OUTPUT_SCOPE blocked；R1 各进程 HWM 超12 GiB blocked，20轮未完成。局部独立开发诊断复核207次接受事务，三个细胞完整7/6/4轮；共同4轮 134常染色体位点 cell-balanced Z-aware 1.411737→1.417277 μm，DAPI discrepancy下降、平均位移58.83 nm，平均 direction cosine约.0097。不是正式终态评价，没有在本地重新执行完整物理证书。终止剩余3C，不以此证明20轮或所有DAPI模型必然失败。
- D5A：聚合观测、nuisance profile、可辨识性及模型失配尚未完全确定。D5A2：预注册 coarse-to-fine 合成筛查 `SYNTHETIC_CAPTURE_NOT_SUPPORTED`；空间捕获扩大不等于真实身份空间恢复，暂不采用 Spatial Multiscale DAPI。
- D5B：1细胞4拷贝12个方向探针，5/12合法且自身下降；chr13 的3个评价位点 DAPI +10.095 nm、PHYSICS −13.339 nm、FULL +4.053 nm（Z-aware improvement），chr12 两位点 DAPI +1.210 nm、PHYSICS −7.023 nm。其余7项最终 history 未通过，不能视为方向错误。局部支持 DAPI 可用信息及目标权衡假说，样本不足以调整全局权重、证明 added value 或可辨识性。保留 DAPI，暂停独立长程研究。
- 所有已反复使用 held-out XYZ 均为固定QC development evaluation，P0_UNTESTED。新候选必须先冻结后实际 XYZ 评价，不能用其选择构象、配准、拟合或调参。原 Z-aware `sqrt(dx²+dy²+max(0,abs(dz)−.15)²)`、Euclidean、逐细胞报告等保持。最终科学目标是实质性空间改善而非 loss/图像 fit 或 nm 级变化。

## 8. H-series and future integration

H1及后续必须继承本合同和原 CCMP/数据/评价合同，不因 Hi-C 研究轮次增加而丢弃 DAPI。保持 population Hi-C JS 主线以及 proper normalized `Q_pop` over complete 46 continuous diploid curves；compartment、TAD、loops、stripes、contact decay 与 CCMP contour density、folding ratio、Rg 的关联在 H-series 独立论证，不将同一 contact data 当独立重复证据。不从未完成单细胞构象拟合 Hi-C 观测/结构参数后冻结重用；共享模型与细胞推断需在同一一致目标中联合或有根据地交替优化。未来 joint objective 的 DAPI weight、严格 probability likelihood、噪声模型、融合方法 **UNSET**；历史2仅供复现。不得让 H-series 的工作改动反向替换本合同 baseline。研究阶段不授予 E/M。

## 9. Repository provenance and later cleanup

`model/dapi/SHA256SUMS.txt` 固定生产模块；`contract_sha256.txt` 固定本合同；`upstream_pins.json` 固定必要上游合同及正式 manifest/registry，`test_pins.json` 固定正式测试。运行 `python -B -m model.dapi.verify` 从仓库根目录进行只读检查。该检查不依赖 `research/`，也不读取评价坐标。每个后续 H 执行包必须继承本合同并验证生产模块，不能把历史路径作为当前运行依赖。原 388 项迁移前参考 pins 仅用于本次迁移对照和未来清理审计，不是正式模块运行依赖。研究输入、结果证据、源码 provenance、原参考执行 ZIP 保存于 `research/dapi/contract_v1_evidence/`，不可覆盖历史证据。

本次只安装，不归档或删除任何旧 research engine、实验结果、仓库外目录或正式数据，不修改原合同、配置、release、HEAD，不 commit，不 push。清理是后续独立阶段，只有迁移结果转交并由用户确认后才可制定精确删除/归档白名单。所有未确认依赖与唯一证据先保留。历史源码硬编码 HEAD 和路径不在本次迁移范围；正式模块不依赖特定 Git HEAD，仍必须通过上述内容哈希校验。新 commit 另行批准。
