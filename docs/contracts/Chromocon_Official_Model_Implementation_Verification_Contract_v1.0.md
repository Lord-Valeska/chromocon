# Chromocon 官方模型实现核验合同 v1.0

**状态：** `IMPLEMENTATION_INDEX_NOT_A_SCIENTIFIC_DESIGN`  
**日期：** 2026-11-20  
**范围：** 记录已经有数值证据的实现不变量、尚未验证的项，以及下一次真实 E/M 之前必须跑的回归。

本文件不是第四份科学设计。物理模型以 `docs/Chromocon_Scientific_Design_v2.0_CN.md` 为准。数据、初始化、评价和 Pre-EM 的科学条款仍以同目录下各自的 v1.0 合同为准。若本索引与那些文件冲突，以原科学合同和研究者的书面决定为准，并记 `CONTRACT_CONFLICT_REQUIRES_OWNER`。不要把这里的状态改成 PASS 来代替新的证据。

下一次任何真实 E1/M1/E2 之前，先运行：

```text
/data/envs/gjepa/bin/python scripts/check_official_model_implementation.py
```

## 1. 活的入口

当前 E 步里的边界和 DAPI 必须从 `reports/round5/r5b_method2_step0_v2_joint_cycle/scripts/cycle_real.py` 进入 `model/e_terms.py`。

- `geometry_terms` 调用 `boundary_energy`。
- `dapi_loss` 调用 `dapi_profiled_loss`。
- 旧的 `v0 + 8192` 窗口不能再出现在 `dapi_loss` 里。

R5D 的 `objective.py` 和 `run_r5d.py` 是历史脚本。若它们再次导入 `cycle_real.dapi_loss`，会走到上面的入口。在 `PRODUCTION_ENTRYPOINT=SAFE` 被新的全周期证据改写之前，不得把这套入口说成已经可以开始正式训练。

## 2. 核验矩阵

| 模块 | 不变量 | 状态 | 证明了什么 | 没有证明什么 |
| --- | --- | --- | --- | --- |
| Dataset / method2 | 8464 valid_primary 去掉 394 个 outlier，8070 个 clean，Task1 为 6810 FIT / 1260 held-out。FIT-only method2。chrX/chrY 单拷贝。训练不读 held-out XYZ。 | `R23_OFFICIAL_RULE` | 划分和默认同源规则已经写进数据合同与 `model/official_homolog_assignment.py`。 | 这不是独立 P0。 |
| Step 0 | 只加载 R22-B 的 28 个冻结 step0。46 条曲线。不重新分配同源，不重跑 200 步 Adam。 | `R22_B_FROZEN_BASELINE` | 文件是后续 E 步的唯一几何起点。 | 历史 direct `1.7999195292607801` μm 只是开发集读数。 |
| Boundary | `sum(w_bp * 10 * (0.1 * softplus(sdf/0.1))^2) / 2_000_000`。SDF 正号在核外。 | `R5F_GATE1_VERIFIED` | 28 细胞比值和 chr7 导数与这道除法一致。 | 不表示核支撑已经和 DAPI 对齐。 |
| DAPI 前向 | 46 条曲线先加成一幅场。每个体素只算一次残差。整幅图只解一次 gain 和 background。chunk 不改变损失。 | `R5F_FORWARD_VERIFIED` | 空洞循环已经去掉。cell010 全体素损失约 `2744317.8087967485`。 | 梯度=`OPEN`。配准=`OPEN`。不能写成 DAPI 整体通过。 |
| DAPI 梯度 | 生产包络导数要与独立场方向导数一致。有限差分必须报告整段 h，不能只挑一个 h。 | `R5G_NUMERICAL_FD_LIMITATION` | R5G 的独立场方向导数与生产反传在 10 个方向上相对差最大约 `3×10^{-8}`。R5F 在 h=`1e-4` 的相对差仍是 cell010 `7.884487187867574e-4`、cell002 `1.4880345306475726e-3`，该次 Gate 保持 FAIL。 | 这不证明 DAPI 与 IGS 已经配准，也不授权 E1。 |
| IGS | 只用 FIT。同源 soft logsumexp。chrX/chrY 单拷贝。σ 来自冻结 `log_fish`。 | `CODE_AUDITED` | 似然里没有硬分配。 | 完整周期没有批准。 |
| Steric | 权重是 Mb。同链 2 Mb 以内排除。强度 0.1，σ = 0.4 μm。 | `R5D_R5E_AUDITED` | 公式与初始化实现一致。 | 全周期的接受门还没有重新验收。 |
| Q | Mb Gram 与 `tau_bp_from_mb` 对应。logdet 保留。`U=0` 的一阶梯度为 0 必须明示。 | `R5D_UNIT_GATE_VERIFIED` | chr21 中点标准差从 `0.004085` μm 变为 `1.692` μm。 | `R_Q=0` 的全局非退化，以及 28 细胞周期，仍是 `UNRESOLVED`。 |
| M1 / Hi-C | H− 与 H+ 共用基础目标。H+ 只多一次 1 Mb cis/trans JS。相对协方差含交叉项。ρ 必须进目标，并且标成未标定。 | `R5D_FORMULA_GATES_VERIFIED` | R5D 的两臂目标和交叉协方差有公式证据。 | 没有证明 Hi-C 带来空间增益。生产接线标 `PENDING_INTEGRATION`。 |
| 评价隔离 | 训练只读 FIT。锁之后才由独立评价读 held-out。 | `CONTRACT_REQUIRED` | 评价合同要求这样做。 | 本轮没有新的 held-out 读数。 |

## 3. 回归命令

边界、DAPI 前向和“真实细胞梯度仍未通过”的记录：

```text
/data/envs/gjepa/bin/python -m pytest tests/test_official_model_implementation_contract.py reports/round5/r5f_gate123_boundary_dapi_feasible_descent/tests/test_boundary_dapi_gates.py -q
```

真实细胞 DAPI 梯度测试必须继续失败或明确保持 OPEN。不允许删掉它来让整套测试看起来全部通过。

## 4. 还不能做的事

`GATE3_FEASIBLE_DESCENT=NOT_AUTHORIZED`，直到研究者同时接受 DAPI 梯度证据和 z 配准结论。`FULL_E1_M1_E2=NOT_AUTHORIZED`。`P0_UNTESTED=YES`。

## 5. R5I 同源过滤

2026-11-20 增加。第 2 节里 Dataset / method2 和 Step 0 两行保持为 R23 与 R22-B 的历史记录，状态不改写成已经失效。当前 active 数据版本是 `task1_iterative_detour_resplit_v1`。

| 模块 | 不变量 | 状态 | 证明了什么 | 没有证明什么 |
| --- | --- | --- | --- | --- |
| 迭代 detour | `z=d/sqrt(0.6^2 g+0.3^2)`，`T=10`，一次删一个再重算，然后重新分拷贝。chr2 始终 DP。`n≤22` 穷举。chrX/chrY 单拷贝。FIT-only 不再删点。 | `R5I_ACTIVE_DEFAULT` | `tests/test_iterative_homolog.py` 用小样例走当前入口。28 细胞 QC 的删除日志与 inlier/excluded 划分闭合。 | 不是独立 P0，也不说明阈值已经标定。 |
| 新 Step 0 | 46 条曲线，粗层拟合，细层系数为零，Adam 为 0。 | `R5I_STEP0_BUILT` | 28 个 checkpoint，1288 条曲线，`xi` 最大绝对值 0。 | `cycle_real.py` 仍加载历史 R22-B。本行不授权 E1。 |

边界、DAPI 前向、DAPI 梯度、Q、Hi-C 和配准各行的状态保持第 2 节原文。`GATE2_DAPI` 的 h=`1e-4` 失败记录不改。`GATE3_FEASIBLE_DESCENT=NOT_AUTHORIZED`。`FULL_E1_M1_E2=NOT_AUTHORIZED`。

回归增加：

```text
/data/envs/gjepa/bin/python -m pytest tests/test_iterative_homolog.py reports/task1/r23_official_method2_qc_adoption/tests/test_r23_adoption.py -q
```
