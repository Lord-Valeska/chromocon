# Chromocon 官方数据合同 v1.0

OFFICIAL_DATASET_STATUS=QC_CONDITIONED_DEVELOPMENT_DATASET

版本日期：2026-11-19。本文件定义 `dataset_version=task1_qc_method2_resplit_v1`。它是 QC 条件化的开发数据，不是 independent blind test，也不是 P0。历史 Task1 的 8464、7107、1357 和对应文件哈希保持不变。历史 checkpoint 不按本版本重解释。

`P0_UNTESTED=YES`。

R23 定版（2026-11-20）：用户批准把本版本定为当前生效的数据规范。`ADOPTION_DATE=2026-11-20`。`OUTLIER_FILTER_OFFICIAL=YES`。评价级别是 `QC_CONDITIONED_DEVELOPMENT_VALIDATION`。R22 文件里的 `QC_CONDITIONED_DEV_PREDICTION` 是同一级别的原标签，不是独立测试。

## 0. 当前生效顺序

1. 输入 `prepared/pgp1/anchors_all.parquet`，SHA256 `157261d485621a2d39183ca6c3cf3a8195dd9514ac218561c83914deb57b56e0`。28 个细胞的 `valid_primary` 为 8464 行。稳定键是 `(cell_key, chr_name, hg38_pos, amp_ind)`。
2. 唯一 curator `reports/task1/r22_shared_qc_resplit_method2_2x2/scripts/curate_qc_split.py` 对这 8464 行调用一次 `homolog_method.best_scale`。输出 `data/outlier_manifest.parquet`，SHA256 `0bcb0e6c9defb210d94d25f6c26d448c56e198ce7bd262e5c161c3b4311bd952`。`lab==2` 的 394 行写入 `data/excluded_outliers.parquet`，SHA256 `c01663bfec44282a2d19894878a0a39d46eeee323cb2cb751874d65d26baead1`，标记 `EXCLUDED_BY_QC`。它们不能回到 FIT、held-out，也不能降权后进入训练。
3. 保留的 8070 行是 clean pool。切分只调用未修改的 `task1_rules.assign_all`。无坐标角色表 `data/role_manifest.parquet`，SHA256 `16f5b7fd866dce3314358da5c7857f87c9f9d7fee09bcff14faabdee01a6f133`。
4. 新 FIT 是 `data/fit_xyz.parquet`，6810 行，SHA256 `f54a72e21141fa939eb8004e1eb66152704bfaea7b1f6b0a9b76236489f71baa`。新 held-out 是 `data/heldout_xyz.parquet`，1260 行，SHA256 `51180c13be532776342fceee60879d564be98342128f8b670de6a039b59d6d34`。同一 clean `row_id` 恰好属于其中之一。
5. 在新 FIT 上单独运行 `method2_inlier.best_scale_no_outlier`。这不是把全 valid 的 A/B 标签裁下来，也不得读取新 held-out 坐标。
6. Step 0 只用新 FIT 和核 mask。细层系数为零，Adam 步数为 0。

正式初始化的坐标读取只能打开第 4 步的 FIT 文件。`clean_valid_xyz.parquet` 只留给已经标明的诊断臂。失败时保留 manifest，不改阈值，不把失败染色体静默当成通过。重现条件是同一 `homolog_method.py` 哈希 `b8f45c1d19d86acaccafdbe72770d3c553824ddc3b07c307500f28e3d3d2b64d` 和同一 `task1_rules.py` 哈希 `232e0e064a9a013f7a72f33a9c7ef1af5f0098c201a3be59292c673be67b70bf`。

旧 7107/1357 分割继续按原文件保存。本版本的评价不能与那 1357 行逐点配对来声称方法改进。

## 1. 来源

28 个细胞与 `task1_rules.EXPECTED_CELLS` 相同。原始表是 `prepared/pgp1/anchors_all.parquet`，SHA256 `157261d485621a2d39183ca6c3cf3a8195dd9514ac218561c83914deb57b56e0`，10471 行。本版本使用其中这 28 个细胞的 `valid_primary`，8464 行。

稳定主键：

`row_id = cell_key|chr_name|hg38_pos|amp_ind`

这 8464 行上该键唯一。同一 `(cell_key, chr_name, hg38_pos)` 有 2 个额外重复，`amp_ind` 不同。坐标是实验室微米 `x_um, y_um, z_um`。`mle_cluster` 取值 0、1、2，计数 3917、2528、2019。`cluster` 只随主键保存，不参与切分。chrX 304 行，chrY 21 行。`model.genome.copy_count` 对 chrX、chrY 返回 1，对常染色体返回 2。

旧 FIT SHA256 `e86309e19bfa2327a4b488d56842122700d9e654e87547fca6923463cfd56abb`。旧 held-out SHA256 `5e8d52560277bd91b8fa3c636ca6b52b672885083335996f0a6192aca766cab0`。旧角色只用于审计，不进入新的 `assign_all`。

## 2. method2

实现文件 `research/homolog/homolog_method.py`，SHA256 `b8f45c1d19d86acaccafdbe72770d3c553824ddc3b07c307500f28e3d3d2b64d`。QC 调用 `best_scale`。常染色体进入 `method2`。chrX、chrY 进入 `best_scale_single` 和 `method2_single`，`method2_search` 必须是 `single_copy`，标签不得为 1。

位点按 `hg38_pos`、再按 `amp_ind` 排序。基因组间隔 `g` 的单位是 Mb。链的单轴方差是 `(scale * sqrt(g))^2 / 3 + 0.02`。`chain_nll` 取高斯负对数密度和 `4.5 + ln(1+d2)` 的较小值。`full_energy` 是同拷贝相邻链代价，加 `LAMBDA=1` 乘到拷贝质心的平方距离，再加 `KAPPA=40` 乘离群点数。

尺度是 `0.20, 0.25, ..., 1.20`。`best_scale` 取平均置信度最高的尺度；`js_round` 把置信度四舍五入到 `1e-4`。并列时 exhaustive 的 `p_map` 更高者优先，然后取离 0.5 最近的尺度。`dp_given_centres` 在固定质心下精确选择 A、B 或离群，最多 `MAX_ROUNDS=30`，从 8 个起点出发。去掉离群点后若剩余 2 到 `EXHAUSTIVE_MAX=22` 个点，`exhaustive_split` 穷举 `2^(n-1)`，第一个剩余位点固定为 A。计算是确定的，没有随机数。`lab==2` 是离群点。

QC 在重划分之前对全部 8464 行只跑一次。curator 是 `reports/task1/r22_shared_qc_resplit_method2_2x2/scripts/curate_qc_split.py`。`CURATOR_ALL_VALID_XYZ_READS=1`。阈值没有按旧的 67、303 或 327 调整。

这次重跑与已有 `research/homolog/method2_all28_valid.csv` 的离群标签完全一致：8070 个保留，394 个删除。按旧 Task1 角色，这 394 个里 327 个来自旧 FIT，67 个来自旧 held-out。这是同一函数和同一批行的重放，不是目标计数。

随后的 assignment 不重新检测离群点。`scripts/method2_inlier.py` 的 `best_scale_no_outlier` 把离群动作的罚写成 `1e12`。chrX、chrY 的重放直接把保留点全部标成 copy 0。在全部 inlier 上，这个重放与 QC 的拷贝标签允许整条染色体对调后的一致率是 1。因此在同一批保留点上，离群项没有再改变划分。FIT-only 的 assignment 仍只看到新 FIT，这是信息访问差异，不是第二次删点。

## 3. 切分

clean pool 有 8070 行。切分调用未修改的 `reports/round4/task1_local_interpolation_split_v1/scripts/task1_rules.py`，SHA256 `232e0e064a9a013f7a72f33a9c7ef1af5f0098c201a3be59292c673be67b70bf`，函数 `assign_all`。

`SALT=Chromocon-Task1-LocalInterp-v1-20261113`，`BIN_BP=250000`，`SIDE_BP=10000000`，`SOFT_FRACTION=0.20`，`N_STRATA=5`。分组单元是 `(cell, chrom, floor((pos-1)/250000))`。同一 clean 集合里重复的基因组位置整组留在 FIT。held-out 的每一行必须在最终 FIT 位置的左右 10 Mb 内各有一个严格不同的位置。配额是 `floor(0.20 * 该细胞该染色体的 clean 行数)`。`assign_all` 不接收坐标。连续两次调用的角色相同。

决策计数：`ACCEPTED` 1243，`BREAKS_BRACKET` 2672，`QUOTA` 4004，`LOCKED_DUPLICATE` 2，`ZERO_SPAN` 21。

新 FIT 6810 行。新 held-out 1260 行。28 个细胞都有 held-out，最少 17 行。chrX 离群 22 行，chrX held-out 40 行。chrY 离群 0 行，chrY held-out 0 行。已删除的行不进入 FIT，也不进入 held-out。

## 4. 产物

目录 `reports/task1/r22_shared_qc_resplit_method2_2x2/data/`。

| 文件 | 行 | SHA256 | 谁可以读坐标 |
| --- | --- | --- | --- |
| `outlier_manifest.parquet` | 8464 | `0bcb0e6c9defb210d94d25f6c26d448c56e198ce7bd262e5c161c3b4311bd952` | curator 与审计 |
| `excluded_outliers.parquet` | 394 | `c01663bfec44282a2d19894878a0a39d46eeee323cb2cb751874d65d26baead1` | 审计 |
| `role_manifest.parquet` | 8070 | `16f5b7fd866dce3314358da5c7857f87c9f9d7fee09bcff14faabdee01a6f133` | 无坐标 |
| `fit_xyz.parquet` | 6810 | `f54a72e21141fa939eb8004e1eb66152704bfaea7b1f6b0a9b76236489f71baa` | 正式 FIT-only 初始化 |
| `heldout_xyz.parquet` | 1260 | `51180c13be532776342fceee60879d564be98342128f8b670de6a039b59d6d34` | 映射冻结后的评价 |
| `clean_valid_xyz.parquet` | 8070 | `865b46faa4da76482cf68872f53b15cac4f742ee4fc02fc3518f00aeebc84bc9` | 仅 `DIAGNOSTIC_ALL_VALID` |

下游训练和正式初始化不得打开 mixed `valid_primary`。A/B 的 `FITTING_HELDOUT_XYZ_READS=0`。

## 5. 信息边界

QC 在切分之前看过全部 valid_primary 坐标，所以后来落入 held-out 的点已经影响 clean pool。即便 A/B 的拟合不看新 held-out 坐标，A/B 也只是 `QC_CONDITIONED_DEV_PREDICTION`。C 用全部 clean 行拟合，是 `IN_SAMPLE_FITTED_DIAGNOSTIC`。D 用全部 clean 行做 assignment、只用新 FIT 拟合，是 `ASSIGNMENT_ORACLE_DIAGNOSTIC`。

本版本的正式评价名称是 `QC_CONDITIONED_DEVELOPMENT_VALIDATION`。它不使用 `INDEPENDENT_TEST` 或 `STRICT_BLIND_HELDOUT`。QC 读过全部 valid_primary 坐标，包括旧 held-out 和后来划入新 held-out 的点，所以即使 assignment 和曲线只看新 FIT，也不能声称对未见 FISH 坐标无泄漏。这次全 valid QC 不推广到未来独立测试。未来独立测试要先有隔离测试集，其坐标不参加 QC、assignment、拟合、模型选择或评价配准。旧 split 和既有 sealed test 的定义与数值不变。

Pre-EM P6 禁止初始化读取 held-out 坐标。本 curator 与该句冲突，Pre-EM 正文没有改。例外只属于这一次 curator，记录为 `PREEM_P6_CURATOR_EXCEPTION_RECORDED`。

## 6. 版本

`dataset_version=task1_qc_method2_resplit_v1`

`qc_version=method2_outlier_all_valid_once_v1`

`split_version=task1_rules_assign_all_on_clean_v1`

`method2_version` 的代码 SHA256 是 `b8f45c1d19d86acaccafdbe72770d3c553824ddc3b07c307500f28e3d3d2b64d`

有效日期 2026-11-19。旧 Task1 文件继续按原哈希使用。本版本只约束明确选用它的运行。

## 7. 当前版本 task1_iterative_detour_resplit_v1

R5I 原位修订（2026-11-20）。修订前 SHA256 `687a7c49ab50aaed7a91612c72be905712d528eedc4ce5b74a26e227cb026b1e`。第 1–6 节和其中的 394、8070、6810、1260 只描述历史版本 `task1_qc_method2_resplit_v1`。那些文件仍在 `reports/task1/r22_shared_qc_resplit_method2_2x2/data/`，不再是当前 active split。

当前流水线读 `research/homolog/homolog_method.py`。对每个 cell×染色体：按 `(hg38_pos, amp_ind)` 排序；阶段 A 用 `split_core`，`kap=1e9`，不把离群当作第三类；`n≤22` 且不是 chr2 时穷举覆盖 DP 标签，chr2 始终 `dp_only=True`；阶段 B 的

`z = d / sqrt(0.6^2 * g + 0.3^2)`，`g = |Δbp| / 1e6` Mb，`d` 是三维 μm。内点 `S = z(prev,i)^2 + z(i,next)^2 - z(prev,next)^2`。端点只保留存在的那一条。`S` 必须严格大于 `DETOUR_T=10` 才删除，一次只删当前最高分，然后重算邻居。一轮删完后重新做阶段 A，直到一轮零删除。点数不少于 2 且无法形成分配时标记 `FAILED_ASSIGNMENT`。单点沿源码落在拷贝 0。chrX/chrY 走 `method2_single`，不拆成两条同源。

这次 curator 读了全部 eligible `valid_primary` 坐标。观察到 8464 行，inlier 7704，excluded 760，删除事件 760，其中 757 次在第 0 轮、3 次在第 1 轮。这些数字是这次运行的计数，不是目标配额。`assign_all` 未改，SHA256 `232e0e064a9a013f7a72f33a9c7ef1af5f0098c201a3be59292c673be67b70bf`。FIT 6528 行，SHA256 `6c2cae6872325f70a73c3c817e7807ed51901f36777e3da798afaee890a18259`。held-out 1176 行，SHA256 `94422e66cbf6f3e3917198203be760f63965bde23742e8d9918a06c8c71b6312`。角色表 SHA256 `92845dcf850a1fc6af3f6d9b43fd543262d265d99623039be321f6abd4db8535`。28 个细胞都有 held-out，最少 13 行。

`OFFICIAL_HOMOLOG_LABEL_SOURCE=FULL_DATA_QC_CLEAN_LABELS`。`HOMOLOG_LABEL_VERSION=full_data_qc_clean_v1`。这是标签版本，不改 `dataset_version=task1_iterative_detour_resplit_v1`，也不改上面的 split。`HOMOLOG_LABELS_UPSTREAM_METADATA=YES`。`FIT_ONLY_REASSIGNMENT=DISABLED`。`POST_QC_OUTLIER_DELETION=DISABLED`。

每个 clean IGS 用 `row_id = cell_key|chr_name|hg38_pos|amp_ind` 继承本次 QC 写出的 `homolog_copy_qc`。常染色体是 0 或 1，chrX 与 chrY 是 0。允许一条染色体的 copy 0/1 名称整体对调，禁止逐点重指定，也禁止再调用 `assign_inliers`。无坐标标签表是 `data/PGP1_Fibroblast/idr0101/official_clean_qc_homolog_labels.parquet`。7704 行 clean、6528 行 FIT、1176 行 held-out 必须一一对应，不能混入已删除的 760 行。

这些标签是算法整理的 IGS 注释。生成它们的 curator 读过全部 valid 坐标，包括后来划入 held-out 的点。它们不是实验直接测定的同源相位，也不能写成与 held-out 无关。

R5I 当时的 FIT-only `assign_inliers` 是历史步骤。它在 FIT 行上整链对调后仍有 67 个点与 curator 标签不同。那个文件 `fit_labels.parquet` 不再是初始化的拷贝来源。


## 8. Round 6 — Official processed paired single-cell inputs: discrete IGS and masked DAPI

R6A 原位修订（2026-11-22）。修订前 SHA256 `cbab92071d5b4fbb03a4d19da1fbee13c31e7a7659ec00e632722cb6172c2830`。iterative detour/outlier QC 和 Task1 FIT/held-out 划分不改。拷贝标签以第 7 节的全数据 QC clean label 为准，不用本目录 CSV 里的 FIT-only 拷贝列做初始化。本轮不读取 Hi-C，也不把单细胞输入的范围写成取消群体 Hi-C。

R6G-A 原位修订（2026-11-24）。修订前本节 SHA 所在文件是 `a8ae662ecd2f48d39d00af56c73a2c6b393003ed06fd5768d3d977aa084f9b00`。760 条删除名单、FIT/held-out 划分和 QC 标签不改。

28 个 active cell 的现行单细胞条件输入是下面三类。强度不再定义核边界。

1. 固定 clean IGS 的 FIT 坐标，以及无坐标的全数据 QC homolog labels。划分不改。`igs_discrete_points.csv` 仍是 7704 行 clean IGS 的数据源，含 `row_id`、基因组坐标、`mle_cluster`、`cluster`、`task1_role`。其中的 `homolog_copy_fit_only` 不是初始化拷贝。held-out 行属于数据源，不是本轮优化进程的输入。优化进程只读 FIT 行和 QC labels。
2. 作者二值 `seg_nucleus.tif` 的冻结几何派生：`M_obs`、`M_N=P(M_obs)` 和连续场，以及坐标元数据。这是正式允许的单细胞核几何观测。预处理进程可以读取作者 mask，按冻结的 P 生成派生。P 只做逐 z 切片 `binary_fill_holes`，以及最低、最高非空层向外各复制一层有效 XY 截面。不膨胀 XY，不用 FIT 或曲线改 mask，不外推强度。训练和优化进程读取登记后的派生支持，不把 `masked_dapi` 的正强度当成核边界。
3. `masked_dapi.tif`：processed DAPI 的真实 `uint16` 强度，先按固定 mask–DAPI 分数的数值最优连续子栈对齐，再用 `seg_nucleus.tif` 逐体素把核外置零。形状是该细胞自己的 `(L, H, W)`。配对、原强度和哈希保持。它是强度观测。初始化不使用强度似然。后续联合模型仍使用 DAPI 强度，这次分离不删除强度模型。

派生 manifest 记录 cell、源文件和派生文件的 SHA256、shape、z/XY padding、物理原点、单位、处理版本，并写明没有强度外推、没有数据驱动的支持扩张。未配对的 35 层 `stain_dapi.tif`、`stain_hyb.tif`、`cy##_ch##.tif`、raw ND2 和历史 `seq_to_dapi_z_offset` 不进入优化进程。预处理全部 28 个 mask 不等于获准对全部细胞做优化。

离散格距是 `x/y = 221.87/2048 = 0.1083349609375 μm`，`z = 0.3 μm`。索引约定 `CSV_TO_IMAGE_ZERO_BASED_CONVENTION`：`x_um → row_0`，`y_um → col_0`，`z_um → z_0`，都是 `ROUND_HALF_UP(value/step) - 1`。这个减 1 只把 CSV 格点编号换成 Python 0-based，不是独立测得的 z 原点。层数不是全体 12 层。`fov007/cell010` 是 12 层；本轮 28 个细胞里 `L=12` 的有 6 个，`L≠12` 的有 22 个。每个细胞的 masked DAPI 和 IGS 共用该细胞自己的 L 层索引。

`s` 和方向来自第 3 节固定分数的 `argmax`，类别 `WORKING_SCORE_ARGMAX`。这是 working alignment estimate，不是作者记录已经证明的物理精确配准。`fov018/cell001` 没有 `stain_dapi.tif`，DAPI 来源是同目录已有的 `018-all-r00-r2.tif`。

全局清单 `data/PGP1_Fibroblast/idr0101/official_paired_manifest_28cells.csv`，SHA256 `732117bcdeef44059155684c8585ca61799015fc5c32496481b9e423b79cd6bc`。

| cell | L | s–end | direction | Dice | margin | masked_dapi SHA256 |
| --- | --- | --- | --- | --- | --- | --- |
| fov007/cell003 | 12 | 5–16 | forward | 0.705364 | 0.000938 | `9c71700989299298c3fb87c8e9076c3cd744a5ccac306a632e53361b04808f3f` |
| fov007/cell005 | 12 | 6–17 | forward | 0.709210 | 0.001489 | `1f9222d61c1a03ce92067272c7f4531b1adc009a67c6369780dde26f1156a7a9` |
| fov007/cell010 | 12 | 6–17 | forward | 0.722612 | 0.000919 | `54a45d6073696fdcdc9b06afdc61a2f2ebc4149a78d7f271863a5a06dae55caf` |
| fov007/cell012 | 12 | 6–17 | forward | 0.588064 | 0.000883 | `746def9a4edd684ef95e4cbd94991731d64184f4808cc893220ea5f0ad7cca3b` |
| fov007/cell013 | 15 | 4–18 | forward | 0.793738 | 0.001129 | `80dd70f3408c080d0453dcb7c53476066d2c742be8c25f5813fd18ba5d917aa6` |
| fov007/cell014 | 15 | 7–21 | forward | 0.681973 | 0.001074 | `c76326315744c2198c3ae4d74c4d029300b6a5c5c23c3017a09c7b022ba91323` |
| fov015/cell011 | 13 | 9–21 | forward | 0.708560 | 0.001654 | `d662af58830ae8d9de26c4ec3c9315b46e1838c52904a4304e231d44fc2261cd` |
| fov016/cell001 | 14 | 7–20 | forward | 0.685560 | 0.000551 | `aeb16305094cb4b3462c6ddeb3aca6f03c1948041dcd27173277211044e459f0` |
| fov016/cell002 | 16 | 6–21 | forward | 0.833503 | 0.004233 | `c543fd68003698e4ae4d84c9228e0d0b33f524446981bef69f4910df02ec2286` |
| fov016/cell005 | 13 | 8–20 | forward | 0.705893 | 0.001140 | `ca75739d41a3e492f3a90025e04a616e784d746eb7943bb7d361e7f3d312e66d` |
| fov016/cell008 | 15 | 8–22 | forward | 0.703144 | 0.001015 | `60e5324ea71c54c64634f369fce974c4af27f4f76a98bf51bd159fb755b54682` |
| fov018/cell001 | 13 | 5–17 | forward | 0.710256 | 0.000224 | `9413d81a34bd2f0c8f9c53e6d2bed1da59d66b75166945e7bc6c6dbe482e99a0` |
| fov018/cell007 | 15 | 6–20 | forward | 0.784209 | 0.003092 | `d91e1dff5841467152b8444ec182a1519d9827f684f22dffd3dc823a198d0084` |
| fov018/cell009 | 12 | 7–18 | forward | 0.612416 | 0.000079 | `a9cb10b0d19f711f278ad044841f7984f9ecb7d78190a9c2d7a428fc74547423` |
| fov019/cell003 | 13 | 6–18 | forward | 0.677362 | 0.000552 | `925e44f392d37daa1090177afafad32d575dd4f1a613d0c544bb285143757918` |
| fov019/cell005 | 13 | 7–19 | forward | 0.705782 | 0.000113 | `2f80f9a7b60c1dd6eb03ac75662964a5dbe6d7db3b259a04c091bcd9943d5dc4` |
| fov019/cell006 | 15 | 7–21 | forward | 0.763385 | 0.001171 | `5893274b5de809395f230e8b90451684d0391e9dc22ea15829ba3853c9d88a7c` |
| fov019/cell007 | 13 | 9–21 | forward | 0.684253 | 0.000188 | `b824d731764a61b845756902e382af7b6e5f78847116bec92a43326fdec596b7` |
| fov019/cell008 | 15 | 8–22 | forward | 0.718287 | 0.000371 | `d2bf0daf837924ea2754723df2583ba60cf56856334516a7bc8db9c1ce8eea24` |
| fov020/cell006 | 13 | 5–17 | forward | 0.826123 | 0.026438 | `b70d8d2212adadaa7cb2d447ec9bfa7358175d07157ecbc7d4546043058996bb` |
| fov022/cell001 | 9 | 3–11 | forward | 0.634284 | 0.003022 | `1574a9f8ad149234d49cc1263351b26342eb568049a0f1caba66da53a37907e4` |
| fov022/cell003 | 12 | 4–15 | forward | 0.662930 | 0.000806 | `a4632dbd56d6ff6ef9ab6a1abb222b03bf546c1694bd4a58c1ef9a0856dd3eae` |
| fov022/cell004 | 16 | 3–18 | forward | 0.788804 | 0.002151 | `3e3318731fd52e94893812278ef2041fa254dbe2e79d0a3c3933d95ef57ab039` |
| fov024/cell001 | 11 | 6–16 | forward | 0.675895 | 0.001154 | `8c70555168b13f451ca6e30965d22e1dbbac6b21cf5514d04c4278274bb10856` |
| fov024/cell002 | 11 | 6–16 | forward | 0.714272 | 0.003116 | `eff806486f6f23c51c6ab64a6e59414f0025ee0d61440458ecfe6bc2b5f372b5` |
| fov024/cell004 | 11 | 6–16 | forward | 0.744127 | 0.001189 | `725f3780751feffd9f787fdc8d2b71663337483fb406ee3cc0bbf0120637c967` |
| fov025/cell001 | 13 | 5–17 | forward | 0.693910 | 0.000098 | `10a9b95bfc3409800234413bcca18812891a5d8141137603cdadfc0efc5bd6d6` |
| fov025/cell005 | 11 | 6–16 | forward | 0.674529 | 0.000208 | `34437a5e323d550e32a3c8e36a04ef98fdb60a67ab39fe29218771d8a2b2a363` |
