# Chromocon 官方 Pre-EM 合同 v1.0

状态：`RESEARCHER_RATIFIED`。

正式正文只在 `docs/contracts/Chromocon_Official_PreEM_Contract_v1.0.md`。`docs/Chromocon_Official_PreEM_Contract_v1.0.md` 是指向该文件的兼容软链接。

本文件只规定已经实现的目标、快照、梯度和接受规则，以及下一轮真实训练必须遵守的门。它不更换生物模型，不改初始化合同，不改评价合同，也不授权开始 E1→M1→E2。2026-11-15 的批准只承认这些工程规则，不授权真实优化，也不授权读取 held-out XYZ。

## P0. 唯一目标

生产目标是正则化变分自由能，不是标准 ELBO。

`J_+ = L_H^CM(Y; Q, η_H) + R_η + Σ_c [KL(q_c‖Q) + E_q L_IGS,c + E_q L_DAPI,c + E_q S_c]`

`J_- = J_+ - L_H`。`R_η = 0`，标记 `EXPLICIT_ZERO_NO_NEW_WEIGHTS`。Hi-C 只在共享 Q 上出现一次。`E_q[S]` 不进入高斯配分。H+ 与 H− 的绝对 J 不排名。

steric 保持强度 0.1、σ_S = 0.4 μm、同链 2 Mb 排除、250 kb 求积、每面板 4 个 Gauss 点。层级是 46 条曲线，V0→V1→V2，每细胞 36186 维。11526 与 10185 维继续拒绝。

## P1. 代码入口

当前已验证的 R18 运行形态：`model/hierarchical_production.py` 的 `r18_preem()` 导出 `model/preem_objective.py`；报告脚本 `reports/task1/r18_preem_optimizer_mc_contract/scripts/r18_joint.py` 负责 build/读取同一只读 snapshot、驱动 `evaluate_cell`、`run_hic`；`model/preem_objective.py` 的 `aggregate_parts` 验证单一 `snapshot_id`、28 个 cell 恰好一次与 H+ Hi-C 恰好一次，并累计梯度。现状是由生产模块与报告 driver 组合完成，不得声称全部已封装为一个可在训练中直接调用的 importable `joint_objective_snapshot` API。

| 入口 | 位置 | 本轮已实现的行为 |
| --- | --- | --- |
| `r18_preem` | `model/hierarchical_production.py` | 返回 `model/preem_objective.py` |
| 快照读取与细胞驱动 | `r18_joint.py` 的 `snapshot_id`、`evaluate_cell` | 同一只读来源生成 28 个细胞部分 |
| 全域 Hi-C 驱动 | `r18_joint.py` 的 `run_hic` | 一次全域 Hi-C，不复制进细胞似然 |
| `aggregate_parts` | `model/preem_objective.py` | 求和前核对快照、28 个细胞各一次和 Hi-C 次数 |
| `dry_run_validate` | `model/preem_objective.py` | 真实快照只做隔离副本上的拟更新，然后丢弃 |
| `kl_q_fixed` | `model/preem_objective.py` | 严格 M 步：q 的均值和协方差不随新 Q 改变 |
| `kl_qb_woodbury` | `model/full_domain_closure.py` | 只作为 `COUPLED_PARAMETERIZED_J`，不是 M 步偏导 |
| MC 接受 | `decision_from_deltas`、`combine_streams` | 单侧区间、峰度弃权和双流一致 |

下一轮进入真实 `optimizer.step` 的前置门：将 `build_preem_snapshot`、`joint_objective_snapshot`、`aggregate_parts`、fixed-q M-step、E2 rebuild、`dry_run_validate`/`atomic_commit_rollback` 这些语义封装为可导入的唯一生产 API。函数名称可沿用经过源码核实的等价现有函数。报告脚本仅作为驱动，禁止保留第二套损失公式。在真实训练前必须重新运行同快照、全 28-cell、完整 Hi-C、梯度聚合、缺项拒绝与回滚测试。未验证该 API 前不得标注 `PRODUCTION_TRAINING_API_READY`。

`engine.py` 的函数体、`full_domain_closure.py` 的公式、初始化合同和评价合同都不因本文件而改变。

## P2. 快照与坐标

快照来源是 R11 seed11 step200、R16 rank-1 warm-start、28 个 Z、R17 位姿和工作 nuisance。cell010 的 R 与 t 是规范固定，不是测量。其余细胞 `R_init = R_align^T`，`t_init = -R_align^T t_align`。δz 初值 0，标记 `NOT_MEASURED`，可在未来训练，但不移动 IGS。

steric 使用由规范系数反解出的实验室曲线。求积基的行和不是 1，所以不能把系数旋转当成节点的刚体变换。7 个元数据 z 偏移保持 JSON null，使用 `MASK_Z_EQUALS_IMAGE_Z_WORKING_ASSUMPTION`。R5X 原位修订（2026-11-22）：PGP1f DAPI/mask 的活动物理层间距改为 0.3 μm。这是用户授权的采集步长修正，不再把 0.4 μm 当作现行工作几何。修订前本文件 SHA256 `a65333d8d49a40b631cc3283957931e445c8320ccd0c2cdaff303c5b39d17682`。共同 z 原点仍未证明，0.3 μm 不是 IGS 与 DAPI 已经共层的结论。steric 的 σ = 0.4 μm 不变。

## P3. 严格 EM 语义

一个 block update 内所有 worker 必须引用同一个不可变 `snapshot_id`，禁止读到不同步的共享 Q 或 nuisance。确定性项与 MC 项在同一 snapshot 上计算。

E-block：固定共享 Q（μ_Q、τ、U）与 Hi-C 工作模型参数，合法更新细胞后验 q_c 的 m_c、Z_c 和明确归属该 block 的细胞位姿、δz、IGS/DAPI 观测 nuisance。如果按实现另设 observation-nuisance block，必须单独列出所有者、固定/更新集合、梯度来源和接受时机。

M-block：固定每个 q_c 的完整密度，包括均值、协方差、熵和相应采样表示。更新共享 Q 及明确属于群体的 Hi-C nuisance，只读取一次完整 population Hi-C，并使用 `KL(q_fixed ‖ Q_new)` 的偏导。不得把 q_B 随 Q 联动的 composite gradient 充作 M-step gradient。

E2：在新的 Q 下重新创建后验参数依赖和独立的目标计算。所有 shared、cell-specific、pose、nuisance 参数须有逐项 owner/step 表。同一物理更新不能在两个 block 被重复记账。block 内暂时固定不等于永久冻结。任何 clipping、preconditioning 或 trust-region 只作用于该 block 已完整聚合的梯度，不得改变唯一 J。

未来真实 M 步必须冻结整个 q，包括均值、协方差和 entropy。只冻结 Z、再让 q 随新 Q 重建，不能代替 `KL(q_fixed‖Q_new)`。E 步在固定 Q 下只更新允许的细胞块，不读 Hi-C 计数。E2 用新 Q 重建 q，不把 `q_fixed` 的算子当成新后验。这些是下一轮的规则。R18 只在私有 toy 张量上演示了 E、M、E2，真实 `optimizer.step` 次数是 0。

cell010 的真实 36186 维上，同一点的固定 q KL 与复合 KL 相差 `1.7e-13`。对 τ_0 的导数分别是 `-85.61848082271445` 与 `-52.51904970032587`。固定 q 导数的中心差分是 `-85.62042328776442`。

## P4. 梯度聚合与候选提交

一个 H+ 部分含 28 个细胞的 KL、IGS、全体素 DAPI、解析 steric，以及恰好一次全域 Hi-C。H− 去掉这一次 Hi-C。worker 缺细胞、重复细胞、快照哈希不同或出现 NaN 时，聚合失败，不用 0 填充。

每个候选按所有权块创建可回滚的 proposal。接受之前不得写 live 参数。提交时应原子地包含所有受影响的 μ_Q、τ、U、28 个 m/Z、R/t/δz、nuisance、optimizers/momentum、RNG 状态、版本/日志/状态指针。拒绝、数值异常或 `INCONCLUSIVE` 必须回到同一 live snapshot，不得只回滚曲线坐标。对多 block 全周期 shadow proposal 亦同。只有满足统一 J 的预先指定验收才能提交完整周期。不把 shadow 当作标准 EM 必然单调。

clip、预条件和信任域只能加在该 block 已经聚齐的梯度上。R18 没有把它们作用到真实参数。

## P5. 配对 MC

只有 IGS 和 DAPI 用 q_B 抽样。同一次抽样同时计算这两项。KL、steric 和 Hi-C 用解析差。θ 与 θ' 共用 `(ξ, ν, e)`，并在各自参数下重新参数化。

方向种子 `20261118`，每细胞一条系数方向，物理 RMS 0.01 μm。流 A `20261119`，流 B `20261120`。G2 单次抽样种子 `20261121`，与两条流分开。R17 的种子 `20261117` 只作回归，不决定接受或拒绝。R18 的随机 0.01 μm 方向只是 acceptance 测试，不是优化器提案。

采用两条独立确认流和 8/16/32/64 的预注册 look 阶梯，以及 common random numbers 的 paired ΔJ。未完成的 look 不退还预算。本协议下每条流至少 n=32 才允许输出 `SUPPORTS_DECREASE` 或 `SUPPORTS_INCREASE`，未达到时一律 `INCONCLUSIVE`。每个 look 的单侧 α=0.00125，按 2 流×4 looks 分配。分别报告均值、样本标准差、SE、上下界、超额峰度、停止原因和实际 n。两流同时上界 <0 才支持下降，同时下界 >0 才支持上升，其余 `INCONCLUSIVE`。若超额峰度 >6 或数值不稳定，必须弃权。峰度 ≤6 并不能证明正态性。该正态近似序贯区间是经过合成控制验证的工程验收启发式，不构成无条件有限样本覆盖或显著性保证。

真实候选 ΔJ 为 `INCONCLUSIVE`，则该候选不能提交。这不代表模型数学失败，也不能降低阈值或利用 held-out 重挑方向。MC 已经实现，并不保证任何真实更新都能被判决。下一轮应按真实候选的统计精度与预登记资源界记录 `ACCEPT`、`REJECT` 或 `INCONCLUSIVE`。

## P6. 数据边界

任何训练、初始化、参数选择、位姿估计、homolog assignment、接受/回滚、早停、候选方向选择、MC 样本或随机种子选择，都不得读取 held-out XYZ 或其派生特征或 score。训练只能使用冻结的 Task1 FIT、同细胞合法 DAPI 和唯一 PGP1f population Hi-C。

经训练集信息完成参数状态、预测样本或分布、坐标系、预测时使用的 homolog 处理与配准、评价窗口和 seed 的 pre-eval lock 后，独立 evaluator 方可按照不变的 Official Evaluation Contract 打开 held-out XYZ，用于明确标为 `DEVELOPMENT VALIDATION` 的空间表现评价。评价不参与该次训练候选的接受、回滚、位姿拟合、参数校准或预测选择。已重复查看的开发 held-out 不得声称 P0 independent test。最终 P0 仍需要全新未触碰数据。若未经正式评价流程，held-out 仅允许整文件哈希，不准解析。

训练和 R18 诊断只读 Task1 FIT。禁止 `heldout_xyz`、`anchors_all`、`benchmark_splits`、`mle_cluster` 进入优化或接受。

### P6.1 R22 curator 的一次性附款

`R22_CURATOR_EXCEPTION`：2026-11-19 的数据整理在切分之前读过全部 `valid_primary` 坐标，其中包含旧 Task1 held-out 和后来进入 `task1_qc_method2_resplit_v1` held-out 的位点。用户已批准这一次 curator。它生成的评价只是 `QC_CONDITIONED_DEVELOPMENT_VALIDATION`。

这条附款不改变上面的训练隔离。此后的初始化、homolog assignment、拟合、接受、回滚和训练仍不得读取 held-out XYZ。它也不授权未来独立测试再用全 valid 坐标做 QC。Pre-EM 的目标、EM 更新、Hi-C 和 Q 不因本附款改变。数据合同、初始化合同和评价合同在数据版本与评价级别上优先于把这次 curator 误读成训练许可；训练隔离仍以本节正文为准。

## P7. 数值门

流式与整图、以及代表有限差分：相对 `1e-6` 或绝对 `1e-8`。小尺寸固定 q 与复合导数的差分门是相对 `1e-4` 或绝对 `1e-8`。cell010 的 `Z=0,U=0` steric 参照仍是 `916.2627313577583`。计数差必须是 0。

## P8. 下一轮真实 EM 才生效的规则

以下条款现在是规则，不是已经发生的训练：

- 真实参数更新前必须通过 `aggregate_parts`，并且 live snapshot 哈希不变。
- 单样本符号不能接受一步。
- 小步 MC 为 `INCONCLUSIVE` 时，这一步不得写入。
- 不得把 H+ 与 H− 的绝对 J 相减来选模型。
- 不得用 held-out 坐标选择步长、种子或检查点。
- `RESEARCHER_RATIFIED` 只表示本文件的工程规则已被研究者认可。它不授权 E1→M1→E2，也不授权打开 held-out 列。

真实训练的状态提交必须在完整的 E/M block 或周期优化、目标数值、同快照聚合、独立 MC 配对差与弃权、安全与泄漏检查都满足之后原子执行。失败或 `INCONCLUSIVE` 时恢复全部模型、posterior、共享与局部 nuisance、optimizer、随机状态和 checkpoint 指针。禁止只恢复几何，或按测试集结果倒退或接受。

## P9. 证据与版本

证据目录：`reports/task1/r18_preem_optimizer_mc_contract/evidence/`。

本轮实测包括 28 细胞完整目标和配对 MC。`P0_UNTESTED` 仍为真。没有 held-out 坐标评分，也没有 Hi-C 空间增益结论。

版本哈希在 `reports/task1/r18_preem_optimizer_mc_contract/evidence/contract_hash.json`。该文件在合同正文冻结后计算，不写进正文。
