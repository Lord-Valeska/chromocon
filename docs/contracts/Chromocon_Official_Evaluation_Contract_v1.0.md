# Chromocon 正式评价合同 v1.0

版本日期：2026-12-06。现行评价口径 `fixed_qc_homolog_v1`。唯一正式实现 `scripts/chromocon_evaluate.py`。本合同原位替换旧发表标签映射与混合似然评价规范；历史分数、报告、manifest 和原合同字节另行保留，不作为现行评价入口。

## 1. 范围、数据及证据类别

当前数据 `task1_iterative_detour_resplit_v1`：28 个 PGP1 细胞、7704 clean 行，FIT 6528 行、held-out 1176 行，二者互斥且并集为 clean。760 条 QC 剔除行不得进入评价。固定输入：

| 文件 | SHA256 |
|---|---|
| `reports/task1/r5i_new_homolog_filter_step0/data/fit_xyz.parquet` | `6c2cae6872325f70a73c3c817e7807ed51901f36777e3da798afaee890a18259` |
| `reports/task1/r5i_new_homolog_filter_step0/data/heldout_xyz.parquet` | `94422e66cbf6f3e3917198203be760f63965bde23742e8d9918a06c8c71b6312` |
| `data/PGP1_Fibroblast/idr0101/official_clean_qc_homolog_labels.parquet` | `bc5b3e4c0f736f998de75230464cf2ffec17331af08cc6c174e4fa289a87608f` |
| `states/step0/registry.csv`（本次 Step0 基线） | `b64f33a4f034458d6fa0fec68c9781b6a86fed9c38a24d04502f48edfb40bd92` |

上游全 clean QC 在划分前读取过后来属于 held-out 的 XYZ，固定标签不是亲本单倍型实测真值。现行证据为 `ALL_DATA_QC_LABEL_CONDITIONED_DEVELOPMENT_VALIDATION`，`P0_UNTESTED=YES`。不得称 independent blind test。拟合、优化、姿态、参数、超参数、种子、候选及配准选择不得使用 held-out XYZ；评价结果只能用于明确标注的开发比较，不得回填某次已冻结的重建。此合同不授权 EM 或新的初始化。

## 2. 固定拷贝及资格

通过唯一 `row_id = cell_key|chr_name|hg38_pos|amp_ind` 一一连接冻结标签表。重复、缺失、字段不一致、非法 copy、域外位置、非有限值均 fail closed。常染色体 `homolog_copy` 为0/1，chrX/Y 为0；所有现行1176行都有合法固定 QC 标签。`mle_cluster`、`cluster`、`homolog_copy_fit_only` 不是现行 copy 定义，不参与映射；不再以 FIT 距离求发表标签映射，不以 held-out XYZ 重新分配。不得删除预测较差的点或以最近同源替代缺失标签。未来真正缺标签的新数据需要另行批准评价合同，而非静默补标签。

评价先验证 registry/manifest、完整46条连续三次 B-spline 及所有实际文件哈希，按无坐标标签表确定固定 row_id/copy，核对 FIT 角色及元数据后写 `pre_eval_lock.json`（含评价代码、合同、冻结数据与几何的身份）。之后才读 held-out 文件字节，核验 SHA256、逐行 identity 及完整 eligibility。曲线用实际全域 knots 和控制点在 hg38 bp 求值，输出物理 XYZ μm；Vlocal 不降级成粗基或离散插值。全流程不更改任何曲线、坐标、标签、sigma、姿态或历史 provenance。评价后复验锁定文件未变。

## 3. 空间指标

令 \(h_i\) 为冻结 `homolog_copy`，\(g_i\) 为 hg38 bp，\(d_i=\Gamma_{h_i}(g_i)-y_i\)。主要指标固定标签 Z-aware direct（μm）：

\[
e_i^Z=\sqrt{d_{ix}^2+d_{iy}^2+\max(0,|d_{iz}|-0.15)^2}.
\]

0.15 μm 来自 IGS z 格距0.3 μm 的半宽，保持正式 dataset 坐标定义；不是 DAPI 的额外 z 配准参数。主要辅助指标固定标签欧氏 \(e_i^E=\|d_i\|_2\)。常染色体主分母1137行、28细胞；chrX 39行、20细胞、chrY 0行分别报告，不混入主分母。无点类别输出 null 与计数0。

常染色体辅助 oracle 诊断：在相同 row_id 上分别计算两种距离的逐点最小值 \(\min_h e_i^Z(h)\)、\(\min_h e_i^E(h)\)，不能取代 fixed 指标。Homolog disagreement 指示函数为 `other_euclidean < fixed_euclidean`，相等另计 ties；不代表上游标签一定错误。所有正式评价均为空间误差；不计算 Unlabeled mixture NLL，不依赖 observation_sigma 或概率混合。

## 4. 聚合、对比与报告

各类别先对每细胞内有效位点等权平均，再对有该类点的细胞等权平均；另报 pooled 点等权统计及每细胞 n。95% CI 用整个细胞作为 bootstrap 单元、有放回抽样2000次、种子20261113、2.5/97.5百分位；少于5个细胞不报区间。不得把位点独立 bootstrap 当细胞间不确定性。后续同一开发集 Step0/E/M 比较采用相同固定资格、row_id、类别与指标，配对差在每细胞先求同一 row_id 的平均差，再按相同细胞重采样；禁止使用不同分母的差作为几何改善证据。配对汇总应保留逐位点输出。历史口径只能作为历史证据或在同一 row_id 上的诊断，不覆盖历史报告。

## 5. 唯一生产入口与代码映射

`python scripts/chromocon_evaluate.py --step0 --output reports/production_integration/step0_fixed_qc_evaluation`：仅对冻结28细胞 registry 的只读评价，输出必须为新目录；`load_registry` 核验 manifest/geometry，`eligibility` 冻结资格，`distances` 定义两种距离，`score_rows` 仅固定拷贝求值并输出诊断，`summary` 定义统计，`evaluate_registry` 保证冻结/读取顺序及输出身份。新增经授权的完整当前 release 初始化可用同一脚本 `--output <完整冻结初始化目录>`（`evaluate_pending`），与发布器需要的 freeze 绑定一致。当前初始化执行授权仍关闭。后续 E/M 冻结几何的加载协议需独立验证后复用同一评价数学函数；本合同不授权该入口。无历史 reports scorer 运行依赖。

正式 Step0 基线的逐位点 CSV、summary JSON 和 pre-evaluation lock 保存在新评价目录。registry、28份 manifest、1288条几何及6种历史合同/依赖版本不重签、不覆盖。历史 scorer 原字节保留作研究证据，不作为当前实现。新增数据、标签或评价模型变更须用户批准。
