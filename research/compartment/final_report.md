# Mega bulk Hi-C 500 kb A/B compartment 研究

日期：2026-11-24。这是 CCMP 初始化之前的独立 compartment 研究。没有运行 CCMP、染色体重建、`Q_pop` 或 E/M，没有读取重建 XYZ 或 held-out XYZ，没有指定 `κ` 或 polymer 参数，没有改冻结剖面、合同、Design 或生产模型。

```text
COMPARTMENT_RESEARCH=COMPLETE
OE_EXPECTED_INCLUDES_ZEROS=YES
OE_DEFINITION_CHANGES_LABELS=NO
COOLTOOLS_EXPECTED_PARITY=PASS
FROZEN_PROFILE_UNCHANGED=YES
CHR12_STRUCTURE=IDENTIFIED
CHR12_MARKER_ORIENTATION=UNINFORMATIVE_AND_ANTI_GC
CHR12_CANDIDATE=RESOLVED_BY_GC_AND_GENE_DENSITY
CHRY_HETEROCHROMATIN=UNRESOLVED_NO_COVERAGE
CHRY_MAPPABLE_BINS=RESOLVED_SAME_TESTS_AS_AUTOSOMES
ARM_SPECIFIC_CALLING_REQUIRED=NO
KAPPA_ASSIGNED=NO
CCMP_BLOCKED_BY_UNRESOLVED_BINS=NO
CCMP_INPUT_READY=NO
```

`CCMP_INPUT_READY=NO` 是因为这份剖面还没有被研究者批准并冻结。它是推荐候选，不是正式输入。未解析的 bin 本身不阻止 CCMP：合同规定这些区间走中性 fallback，不补 A/B。

## 1. 合同要求

现行初始化合同是 `docs/contracts/Chromocon_Official_Initialization_Contract_v1.0.md`，SHA256 `79373bd5feb739f42377a2b80afc5155fc2b1f295cb142189ce40de6f86e8fa1`。第 6.1 节要求正式群体剖面来自 PGP1f mega bulk Hi-C 的 500 kb bins，带可追溯的 A/B、score、有效性和未解析标记。结构识别和 A/B 方向都要有独立证据。没有证据就保留 unresolved。剖面不得依赖重建坐标或 held-out。既有文件只是历史证据，不是已经确认的 CCMP 输入。

第 6.2 节的 `κ` 范围不在本研究里。候选剖面没有 `kappa_star`。

## 2. 现有实现的数学

代码在 `reports/round6/r6d_hic500_ab_compaction_200step/scripts/compartment_500kb.py`。输入是 `PGP1_Fibroblast_mega_hg38.mcool` 的 `500000` 分辨率，SHA256 `33e7349a021e0a77a0ca2f35792d1c35534a54a5cac179d2376965bdf6b7aa44`。cooltools 没有使用。步骤是：

1. 有效 bin：cooler `weight` 有限，原始行和大于 0，bin 内 N 的比例小于 0.5。
2. 平衡矩阵只保留有效 bin，按压缩后的下标距离 `d` 取正值对角的均值作为期望。基因组上的空隙被压掉，`d` 不是固定的 500 kb。
3. `O/E` 的非有限项用该行有限值的中位数填上，再做 Pearson 相关。对角设为 1。
4. 对相关矩阵做 `eigh`，取最大的三个特征值。在 `|corr(PC, bin start)| < 0.7` 的向量里选 saddle 最大的一个。saddle 是基因组距离至少 2 Mb 的 bin 对上，同号 `log(O/E)` 均值减去异号均值。
5. 这个向量先按基因数转成正相关。若该染色体有成纤维细胞 marker（COL1A1、COL1A2、DCN、LUM、PDGFRA）的 TSS 落在有效 bin 里，再用这些 bin 的中位数决定是否整条翻转。翻转后若与基因密度或 GC 的相关小于 −0.15，整条染色体标成 `COMPARTMENT_ORIENTATION_UNRESOLVED`。
6. chrX 或 chrY 的有效 bin 比例低于 0.5 时，整条标成 `UNRESOLVED`。saddle 不是正数时也标 `UNRESOLVED`。

冻结文件 `reports/round6/r6d_hic500_ab_compaction_200step/evidence/hic500_compartment_profile.parquet` 的 SHA256 仍是 `3ef1b6ef3f791d3109046203d50ff193cedb7bfc63f54a1769efe8418591d00b`。本研究没有覆盖它。

独立重算使用同一 mask 和同一套压缩下标 O/E。按 GC 定向后的 PC1 与冻结 `raw_eig` 的相关系数在 24 条染色体上都是 1.0。冻结向量的数值可以复现。问题不在特征分解的实现，而在 chr12 的定向规则和 chrY 的整条染色体覆盖率门。

文献上的标准是：Lieberman-Aiden 等（Science, 2009）用 O/E 的相关矩阵第一特征向量，并用基因密度确定符号，使正号对应开放、基因丰富的 A compartment。Imakaev 等（Nature Methods, 2012）在此之前做迭代校正；这里使用的是 cooler 已有的 balance weight。Rao 等（Cell, 2014）说明第一主成分有时跟踪染色体臂，这时 compartment 在后续成分或分臂计算里。cooltools 的 `eigs_cis` 默认用 GC 给特征向量定符号。本研究的候选规则同时要求 GC 和基因密度，避免单一注释翻转整条染色体。

## 3. 候选规则

候选计算改用基因组下标距离：两个有效 bin 的 bin 序号差是 `d` 时，期望是所有相差 `d` 个 500 kb bin、且接触为正的有效对的均值。相关、特征分解和 saddle 的定义与上面相同。定向只做一件事：把所选 PC 乘一个符号，使它与 GC 正相关，并要求这时与基因密度的相关大于 0.15。marker 只作诊断，不参与翻转。有效 bin 比例低于 0.5 时，第一轮不给整条染色体标 A/B。30 次 jackknife、每次丢掉 10% 的有效 bin，符号一致率低于 0.9 则标不稳定。

24 条染色体的所选成分都是 PC1。没有任何一条是 PC1 被染色体臂主导、而 compartment saddle 落在 PC2 或 PC3 上。因此没有改用分臂 calling。chr21 的 PC1 与基因组位置的相关绝对值是 0.692，是全基因组最高，但仍低于 0.75，而且 PC1 的 saddle 是 0.795，PC2 只有 0.096。

压缩下标 O/E 和基因组距离 O/E 的 PC 相关，除 chr9（0.949）和 chrY（0.903）外都大于 0.992。chr9 上两种算法符号不同的 17/217 个 bin，冻结分数绝对值的中位数是 0.0187，保留符号的 bin 是 0.0701。差别在接近 0 的边界 bin，不是第二条 compartment。

## 4. 二十四条染色体

候选 PC1 都已按 GC 定向。saddle 是基因组距离 O/E 上的同号减异号。jackknife 是符号一致率。

| chrom | 旧状态 | 候选 | 有效/总 | PC1 方差比 | PC1/PC2 特征值 | arm | saddle | GC | 基因 | jackknife | 与冻结 oriented PC 的相关 | 符号不同的比例 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chr1 | VERIFIED | RESOLVED | 432/498 | 0.432 | 186.61/65.44 | 0.206 | 0.597 | 0.527 | 0.450 | 0.997 | 0.994 | 0.009 |
| chr2 | VERIFIED | RESOLVED | 466/485 | 0.462 | 215.39/58.16 | 0.015 | 0.538 | 0.602 | 0.498 | 0.998 | 0.999 | 0.000 |
| chr3 | VERIFIED | RESOLVED | 388/397 | 0.385 | 149.40/86.89 | 0.141 | 0.490 | 0.575 | 0.503 | 0.997 | 0.999 | 0.005 |
| chr4 | VERIFIED | RESOLVED | 373/381 | 0.385 | 143.43/72.62 | 0.131 | 0.395 | 0.537 | 0.480 | 0.997 | 0.999 | 0.003 |
| chr5 | VERIFIED | RESOLVED | 346/364 | 0.403 | 139.35/52.20 | 0.044 | 0.471 | 0.536 | 0.277 | 0.997 | 0.999 | 0.006 |
| chr6 | VERIFIED | RESOLVED | 332/342 | 0.460 | 152.73/39.84 | 0.133 | 0.554 | 0.485 | 0.279 | 0.997 | 0.999 | 0.006 |
| chr7 | VERIFIED | RESOLVED | 300/319 | 0.448 | 134.29/46.59 | 0.152 | 0.603 | 0.434 | 0.403 | 0.993 | 0.998 | 0.020 |
| chr8 | VERIFIED | RESOLVED | 277/291 | 0.407 | 112.63/45.42 | 0.055 | 0.508 | 0.438 | 0.470 | 0.996 | 0.999 | 0.018 |
| chr9 | VERIFIED | RESOLVED | 217/277 | 0.401 | 86.91/35.72 | 0.366 | 0.577 | 0.634 | 0.456 | 0.995 | 0.949 | 0.078 |
| chr10 | VERIFIED | RESOLVED | 255/268 | 0.479 | 122.27/46.35 | 0.114 | 0.660 | 0.409 | 0.436 | 0.996 | 0.999 | 0.008 |
| chr11 | VERIFIED | RESOLVED | 256/271 | 0.456 | 116.71/41.24 | 0.004 | 0.692 | 0.653 | 0.331 | 1.000 | 0.999 | 0.004 |
| chr12 | ORIENTATION_UNRESOLVED | RESOLVED | 259/267 | 0.433 | 112.25/43.88 | 0.014 | 0.614 | 0.520 | 0.432 | 0.996 | −0.998 | 0.992 |
| chr13 | VERIFIED | RESOLVED | 188/229 | 0.389 | 73.09/32.44 | 0.199 | 0.471 | 0.620 | 0.564 | 0.994 | 1.000 | 0.005 |
| chr14 | VERIFIED | RESOLVED | 174/215 | 0.524 | 91.18/23.37 | 0.130 | 0.618 | 0.562 | 0.513 | 0.994 | 1.000 | 0.000 |
| chr15 | VERIFIED | RESOLVED | 152/204 | 0.528 | 80.31/26.33 | 0.003 | 0.806 | 0.472 | 0.567 | 0.993 | 1.000 | 0.007 |
| chr16 | VERIFIED | RESOLVED | 146/181 | 0.465 | 67.94/19.48 | 0.013 | 0.851 | 0.779 | 0.703 | 0.989 | 0.993 | 0.014 |
| chr17 | VERIFIED | RESOLVED | 151/167 | 0.559 | 84.43/17.97 | 0.077 | 0.883 | 0.542 | 0.485 | 0.993 | 0.999 | 0.020 |
| chr18 | VERIFIED | RESOLVED | 147/161 | 0.509 | 74.83/19.15 | 0.175 | 0.560 | 0.459 | 0.410 | 1.000 | 0.998 | 0.014 |
| chr19 | VERIFIED | RESOLVED | 111/118 | 0.492 | 54.66/16.09 | 0.241 | 0.810 | 0.675 | 0.507 | 0.990 | 0.999 | 0.018 |
| chr20 | VERIFIED | RESOLVED | 118/129 | 0.498 | 58.71/18.71 | 0.269 | 0.788 | 0.678 | 0.484 | 1.000 | 0.995 | 0.000 |
| chr21 | VERIFIED | RESOLVED | 68/94 | 0.484 | 32.93/11.16 | 0.692 | 0.795 | 0.706 | 0.353 | 1.000 | 0.999 | 0.000 |
| chr22 | VERIFIED | RESOLVED | 65/102 | 0.479 | 31.12/10.60 | 0.030 | 0.669 | 0.326 | 0.606 | 1.000 | 1.000 | 0.015 |
| chrX | VERIFIED | RESOLVED | 291/313 | 0.297 | 86.37/44.22 | 0.077 | 0.355 | 0.636 | 0.515 | 0.989 | 0.992 | 0.021 |
| chrY | UNRESOLVED | PARTIAL | 32/115 | 0.280 | 8.97/6.26 | 0.060 | 0.349 | 0.676 | 0.423 | 1.000 | 0.903 | 见下文 |

除 chr12 外，与冻结 oriented PC 符号不同的 bin 都靠近 0。chr7 上 6 个不同号 bin 的冻结分数绝对值中位数是 0.0018，同号 bin 是 0.061。这些边界 bin 的符号对 O/E 的距离定义敏感，不构成另一套 A/B。

未解析 bin 共 645/6188，占 bin 长度的 0.1026。其中大部分是 N 比例高或没有 balance weight 的着丝粒、短臂异染色质和 chrY 异染色质。它们在冻结剖面里本来就没有 `κ*`。

## 5. chr12

结构是清楚的。有效 bin 259/267。PC1 解释 0.433 的相关矩阵迹，特征值 112.25 对 PC2 的 43.88。与基因组位置的相关只有 0.014，不是臂或着丝粒主成分。saddle 是 0.614。在保持距离衰减、打乱同一距离上 O/E 的 100 次零假设里，saddle 的 95% 分位是 0.055，方差比的 95% 分位是 0.016，没有一次达到观测值。jackknife 符号一致率 0.996。

未解析的原因只有定向。LUM（TSS 91,111,493）和 DCN（TSS 91,182,823）落在同一个 bin `chr12:91,000,000-91,500,000`。该 bin 的冻结 `raw_eig` 是 −0.008077。两条基因不是两次独立观测。R6D 用这个负的中位数把整条染色体乘 −1。翻转后基因密度相关是 −0.443532，GC 相关是 −0.522398，于是整条被标成 `COMPARTMENT_ORIENTATION_UNRESOLVED`。代码里判断 marker 是否互相冲突时，只看绝对值大于 0.1 的 bin；0.008 不进入这个判断，所以它没有被当成“marker 自己冲突”，却仍然翻转了 133 Mb。

chr4 的 PDGFRA、chr7 的 COL1A2、chr17 的 COL1A1 的定向符号是 +1，与 GC 和基因密度一致。marker 规则不是处处错误。它在 chr12 上使用了一个接近 0 的 bin。

候选 PC 与 GC 的相关是 +0.520，与基因密度是 +0.432。相对冻结的 marker 定向 PC，259 个有效 bin 里 257 个符号相反，相关是 −0.998。剩下 2 个同号 bin 的冻结分数绝对值中位数是 0.0034。候选因此是把已经算对的 `raw_eig` 用作 A/B，而不是另一条特征向量。正号是 A，负号是 B：109 个 A，150 个 B，8 个无效 bin 仍是 UNRESOLVED。

图：`research/compartment/figures/chr12_orientation_tracks.png`，`figures/saddle_chr12.png`，`figures/pc1_chr12.png`。

## 6. chrY

115 个 bin 里 83 个无效，无效 bin 的 N 比例中位数是 1。这是 Y 异染色质和不可比对序列，不是算错的 mask。有效 bin 是 2.5–21.0 Mb 的 31 个，外加一个孤立的 56.5 Mb。有效比例 0.278，所以 R6D 把整条标成 `UNRESOLVED`。这个门回答的是“整条染色体有没有被测到”，不是“测到的 bin 有没有 compartment”。

在 32 个有效 bin 上，PC1 不是臂成分（arm 相关 0.060）。PC2 的 saddle 是 −0.298，compartment 信号在 PC1 而不在后续成分。GC 相关 0.676，基因密度相关 0.423。jackknife 符号一致率 1.0。去掉与其他有效 bin 相距超过 5 Mb 的孤立 bin 后，其余 bin 的符号一致率也是 1.0。200 次距离打乱零假设的 saddle 95% 分位是 0.190，观测是 0.349；方差比 95% 分位是 0.127，观测是 0.280。零假设都没有达到观测值。

56.5 Mb 这个孤立 bin 的 PC 分数是 0，标成 `UNRESOLVED_ISOLATED_BIN`，不赋 A/B。其余 31 个可定位 bin 按同一套 GC 定向标成 5 个 A 和 26 个 B。83 个无覆盖 bin 保持 `BIN_INVALID`。chrY 的染色体判决是 `PARTIAL_MAPPABLE_RESOLVED`：可定位部分有证据，异染色质没有，不把后者补成 A 或 B。

chrY 的谱间隙是全基因组最小的，`(8.967−6.263)/8.967 = 0.302`。chrX 的 PC1 方差比是 0.297，和 chrY 的 0.280 接近，但 chrX 的样本是 291 个 bin。chrY 的标签只应覆盖那 31 个 bin，并且在正式采用前单独过目。图：`figures/pc1_chrY.png`，`figures/saddle_chrY.png`。

## 7. 与冻结剖面的比较

冻结剖面 6188 行。有 `κ*` 的是 5253 行。候选有 A/B 的是 5543 行。差正好是 chr12 的 259 个有效 bin 和 chrY 的 31 个可定位 bin。其他染色体的 A/B 符号在非边界 bin 上与冻结 oriented PC 一致。chr12 的候选符号等于冻结 `raw_eig` 的符号，也就是基因密度和 GC 已经支持、但被 marker 翻转掉的那个方向。

连续分数不能跨染色体直接比较。特征向量在有效 bin 上是单位范数，所以均方根是 `1/sqrt(n_valid)`。chr2 是 0.0463，chr22 是 0.124，chrY 是 0.177。同样的生物学强度，在短染色体上数值更大。CCMP 如果使用连续 score，必须在染色体内比较，或者另行规定染色体内的尺度。本研究不提供这个尺度，也不提供 `κ`。可以跨染色体使用的是 A/B 符号和 unresolved 标记。

## 8. 对 CCMP 的含义

推荐候选是 `research/compartment/evidence/candidate_compartment_profile.parquet`。第 10 节核验之后的 SHA256 是 `1f6fdad95f6b535f758ab4118e3a1a03cc1efc263973018b8870601874968935`。正的 `candidate_pc` 是 A，负的是 B。`candidate_ab=UNRESOLVED` 的 645 个 bin、约占 bin 长度 10.3%，不赋 A/B。chr12 不再整条空缺。chrY 只有 2.5–21.0 Mb 的 31 个 bin 有 A/B，其余 41.73 Mb 的 bin 长度没有标签。A/B 标签与包含零接触之前的候选相同。

这些未解析区间不阻碍 CCMP。合同第 6.4 节已经规定：没有定义的 bin 不虚构 A/B，Level 2 对它们不适用，中性护栏要单独校准。着丝粒和 Y 异染色质属于这一类。阻碍正式 CCMP 的不是这些 bin，而是两件还没有做的事：研究者是否批准并冻结这份候选，以及第 6.2 节的 compaction 和 polymer 参数。后者不在本研究范围内。

`CCMP_INPUT_READY=NO`。原因是候选尚未被批准为正式输入。科学上，常染色体和 chrX 的候选可以替换冻结剖面里对应的 A/B 方向；chr12 用 GC 与基因密度的方向；chrY 的 31 个可定位 bin 可以带上，但应在批准时单独确认。在那之前不要启动 CCMP initialization。

## 10. 期望定义核验

上一份候选的期望只对正接触取平均。标准定义是同一基因组距离上全部有效 bin pair 的平衡接触均值，零接触留在分母里。cooltools 0.7.1 的 `balanced.avg` 就是 `balanced.sum / n_valid`。这次用同一 mask、同一 GC 与基因密度定向，只改这个均值。

在现行 500 kb 平衡矩阵里，有效 bin 之间的接触没有零。chr1 有 93,096 对，chr9 有 23,436 对，chr12 有 33,411 对，chrY 有 496 对，零接触都是 0，最小正接触分别是 5.01e-5、8.89e-5、7.92e-5 和 7.07e-4。因此“只统计正值”和“包含零”在这份数据上是同一个数。24 条染色体上，两种 PC 的最大绝对差是 0，A/B 标签差异是 0。强 bin 和接近零的边界 bin 都没有符号变化。chr9、chr12、chrY 的 saddle、jackknife 和零假设结论也不变。

这不是实现把两种期望写成了同一份数组。cooltools `expected_cis(smooth=False, ignore_diags=0)` 在有限 weight 的 bin 上，与这里包含零的期望的最大相对差是 5.44e-16，中位数相对差是 0。公式对上了。只是这份 mega 矩阵在 500 kb 的有效对里没有零可加。

cooltools 的 `E1` 不是同一条特征向量。`cis_eig` 直接分解 `O/E - 1`，候选分解的是 O/E 行的 Pearson 相关，也就是 Lieberman-Aiden 的相关矩阵。mask 在 chr9、chr12、chr21、chrY 上与有限 weight 的 bin 数相同，所以差别不是 mask。相关是 0.901 到 0.975，chrY 是 0.702。chr9 有 3/217 个符号不同，chr12 有 2/259 个，这些 cooltools `|E1|` 的中位数约 0.007。chrY 有 3/31 个不同：8.0 Mb 和 10.0 Mb 在候选里是接近零的 B（−0.011、−0.020），11.0 Mb 是 B（−0.095），cooltools 这三处是正的。不把分解对象从相关矩阵改成 `O/E - 1`。那会超出这次要隔离的期望定义，也会离开已经与冻结 `raw_eig` 对齐的算法。

chrY 的部分解析、孤立 bin 和零假设现在都在 `research/compartment/src/build_candidate.py` 里。有效比例低于 0.5 时，只在通过距离打乱零假设、GC、基因密度和 jackknife 的非孤立 bin 上给 A/B。最近的其他有效 bin 超过 5 Mb 的 bin 不进入这次分解，标签保持未解析。种子是 null `20261124`、jackknife `20261125`，各 100 次和 30 次。chrY 去掉 56.5 Mb 之后，saddle 是 0.346109，零假设 95% 分位是 0.236597，100 次里没有达到观测值；jackknife 符号一致率是 0.964286。结果仍是 5 个 A、26 个 B，83 个无覆盖 bin 加 1 个孤立 bin 未解析。chr12 的 saddle 是 0.613696，零假设 95% 分位是 0.074378。

推荐剖面是包含零接触的这一份。在当前矩阵上它与正接触版本逐位相同，并且和 cooltools 的期望一致。若以后的矩阵在有效对里出现零接触，同一入口会按标准期望重算，而不需要再改规则。

最终文件 `research/compartment/evidence/candidate_compartment_profile.parquet`，SHA256 `1f6fdad95f6b535f758ab4118e3a1a03cc1efc263973018b8870601874968935`。6,188 行。A 2,454，B 3,089，未解析 645。列里保留 `candidate_pc`、`candidate_ab`，以及对照用的 `positive_only_pc`。没有 `κ`。

`CCMP_INPUT_READY=NO`。这份剖面提交研究者批准。未解析 bin 仍不阻碍 CCMP，但在批准并冻结之前不是正式输入。

## 11. 复现

```text
/data/envs/r6ga/bin/python -m venv --system-site-packages /data/envs/compartment
/data/envs/compartment/bin/pip install 'cooltools==0.7.1'
/data/envs/compartment/bin/python research/compartment/src/build_candidate.py
```

这一条命令从 mcool 和冻结剖面的 mask、GC、基因数生成最终 parquet。它包含全部有效 pair 的期望、cooltools 对照、chrY 的部分解析、孤立 bin 排除和距离打乱零假设。不改冻结剖面。对照表是 `research/compartment/evidence/oe_definition_comparison.csv` 和 `evidence/cooltools_expected_parity.csv`。零假设在 `evidence/saddle_null.json`。PC 轨迹是 `figures/pc1_chr*.png`，chr9、chr12、chrY 的 saddle 是 `figures/saddle_chr9.png`、`figures/saddle_chr12.png`、`figures/saddle_chrY.png`。

```text
FROZEN_PROFILE_SHA256=3ef1b6ef3f791d3109046203d50ff193cedb7bfc63f54a1769efe8418591d00b
CANDIDATE_PROFILE_SHA256=1f6fdad95f6b535f758ab4118e3a1a03cc1efc263973018b8870601874968935
CANDIDATE_PATH=research/compartment/evidence/candidate_compartment_profile.parquet
MCOOL_SHA256=33e7349a021e0a77a0ca2f35792d1c35534a54a5cac179d2376965bdf6b7aa44
COOLTOOLS_VERSION=0.7.1
COOLTOOLS_EXPECTED_MAX_RELATIVE_DIFFERENCE=5.438964481960187e-16
ALLPAIRS_VS_POSITIVE_ONLY_MAX_ABSOLUTE_PC_DIFFERENCE=0
INITIALIZATION_CONTRACT_SHA256=79373bd5feb739f42377a2b80afc5155fc2b1f295cb142189ce40de6f86e8fa1
CONTRACTS_DESIGNS_PRODUCTION_PROFILE_CHANGED=NO
KAPPA_OR_POLYMER_PARAMETERS_SET=NO
CCMP_INITIALIZATION_EXECUTED=NO
HELDOUT_OR_RECONSTRUCTED_XYZ_OPENED=NO
CCMP_INPUT_READY=NO
```
