# PGP1 reconstruction preparation

本轮把已经核实的 28 个 PGP1 细胞做成后续优化可以直接读取的接口，并固定 held-out anchor 评价。没有改原始 TIFF、CSV 或 mcool，没有训练模型，也没有实现 optimization diffusion。

坐标用第 10 节核实的官方映射 B，不再搜索整数偏移：

- `voxel_y = rint(x_um * 9.2306)`，沿 `ImageLength`
- `voxel_x = rint(y_um * 9.2306)`，沿 `ImageWidth`
- `voxel_z = ROUND_HALF_UP(float(z_um) * 2.5)`

`z_um` 仍是原始定位值，量化在 0.3 µm 网格上。0.4 µm 只用于图像层号，没有写回 `z_um`。DAPI 与 sequencing stack 的相同数组下标不表示同一物理平面。

## 1. 数据接口

清单在 `prepared/pgp1/manifest.json`。读取函数在 `prepared/pgp1/interface.py`。

每个细胞记录：

| 字段 | 内容 |
|---|---|
| `sequencing.files` | 18 cycle × 4 channel 的相对路径，共 72 个 TIFF |
| `sequencing.shape_zyx` | 测序体积，轴顺序 Z, Y, X，`uint16` |
| `dapi` | 35 层 DAPI 路径和 shape。`z_alignment_to_sequencing` 固定为 `unresolved` |
| `hybridization_probe` | 杂交探针体积路径。它不是 chromatin density |
| `nucleus_mask` | `seg_nucleus.tif`，shape 与测序体积相同 |
| `cell_id` | IDR 全局细胞号 |

`fov018/cell001` 没有标准 stain 文件名。DAPI 是 `018-all-r00-r2.tif`，杂交探针是 `018-all-r00-r1.tif`。这一点在第 9 节由文件大小核对过。

全部 anchor 在 `prepared/pgp1/anchors_all.parquet`，10,471 行，没有划分角色。列包括：

`cell_key, fov, fov_cell, cell_id, amp_ind, x_um, y_um, z_um, voxel_x, voxel_y, voxel_z, hg38_chr, chr_name, hg38_pos, valid_primary, cluster, mle_cluster, purity_score, match_score, hamming_dist, frag_len, region_size`

`valid_primary` 为真的条件是 `hg38_chr` 在 1–24 且 `hg38_pos > 0`，共 8,464 行。`chr_name` 把 23、24 写成 `chrX`、`chrY`，依据是坐标范围与 hg38 长度一致；原始整数仍在 `hg38_chr`。

```python
from prepared.pgp1.interface import load_manifest, load_anchors, load_benchmark_splits, load_hic
```

三个 benchmark 细胞的约束只能使用 `load_benchmark_splits(role="train")`。`anchors_all.parquet` 是完整档案，不能当作这三个细胞的 anchor constraint。

## 2. 三个 benchmark 细胞

| 细胞 | cell_id | 全部 anchors | 有效 anchors | 测序 shape (Z, Y, X) | DAPI shape |
|---|---:|---:|---:|---|---|
| fov018/cell001 | 85 | 728 | 601 | 13, 185, 208 | 35, 185, 208 |
| fov007/cell003 | 29 | 504 | 420 | 12, 163, 211 | 35, 163, 211 |
| fov025/cell005 | 106 | 211 | 171 | 11, 218, 254 | 35, 218, 254 |

有效 anchors 之外的行保留在完整表里，角色是 `excluded_not_valid_primary`：分别是 127、84、40 行。它们不进入 train，也不进入 held-out。

## 3. Homolog 标签

没有重新聚类，也没有改 `cluster` 或 `mle_cluster`。比较只在 8,464 个有效 anchors 上进行。两套标签都明确赋值，指两者都在 {1, 2}，不包括 0。

| 量 | 结果 |
|---|---:|
| 两套方法都有明确赋值 | 4,119 / 8,464（48.7%） |
| 其中直接相同 | 53.6% |
| 全部把 `mle_cluster` 的 1/2 对调后 | 46.4% |
| 每个 cell × chromosome 选择更一致的那种 1/2 对应后 | **99.1%**（4,081 / 4,119） |
| `mle_cluster = 0` | 3,917（46.3%） |
| `mle_cluster = 1` | 2,528 |
| `mle_cluster = 2` | 2,019 |

1/2 的方向在不同细胞、不同染色体上并不统一，所以全局对调只有 46.4%。按 cell × chromosome 允许交换之后，只剩 38 个 anchor 对不上。两套标签描述的是同一套 territory，只是编号方向不固定。

空间分离用原始 `x_um, y_um, z_um` 的质心，不用图像层号替换 `z_um`。一个 cell × chromosome 在 `mle_cluster` 1 和 2 上各至少有 5 个点时才比较，共 188 组。质心距离中位数 **9.78 µm**。按染色体的中位数大约是 chr14 的 5.9 µm 到 chr2/chr3 的 12.0 µm。

没有达到这个比较条件的染色体是 chr17、chr19、chr21、chr22、chrX、chrY。其中 chr19、chr21、chr22、chrY 的有效 anchors 全部是 `mle_cluster = 0`。chrY 只有 14 个细胞、21 个点。chr22 的每细胞中位数是 2。646 个 cell × chromosome 组合里，423 个被标成点数少于 5、缺一个 homolog，或多数点未赋值。明细在 `prepared/pgp1/homolog_cell_chromosome.csv` 和 `homolog_by_chromosome.csv`。

## 4. Held-out split

种子 `20261012`。只划分有效 anchors，按染色体分开。一条染色体少于 5 个有效 anchor 时不留出，全部进入 train，并记为 `too_sparse_all_train`。否则留出比例是 `ROUND_HALF_UP(0.2 × n)`。

为避免某个已标注 homolog 在训练集里消失：

- `mle_cluster` 为 1 或 2 且只有 1 个点时，该点锁定在 train。
- 某一类至少有 2 个点时，先随机保留 1 个在 train，再从其余点里抽 held-out。

`cluster` 不参与抽样。划分之后检查它是否把某一类从 train 中拿空；这三个细胞没有发生这种情况。

| 细胞 | train | held-out | 留出比例 | 未划分的非有效行 |
|---|---:|---:|---:|---:|
| fov018/cell001 | 481 | 120 | 20.0% | 127 |
| fov007/cell003 | 335 | 85 | 20.2% | 84 |
| fov025/cell005 | 141 | 30 | 17.5% | 40 |

fov025/cell005 低于 20%，因为 7 条染色体少于 5 个点，全部留在 train：chr13（4）、chr15（3）、chr17（2）、chr18（4）、chr19（1）、chr21（1）、chrY（1）。chr16 和 chr22 在这个细胞里没有有效 anchor。另外 fov018/cell001 的 chrY（2 个点）和 fov007/cell003 的 chr21（2 个点）也全部在 train。fov007/cell003 没有 chr22 和 chrY 的有效 anchor。

划分表是 `prepared/pgp1/benchmark_splits.parquet`，按染色体的说明是 `benchmark_split_by_chromosome.csv`。完整、不带角色的版本是 `anchors_all.parquet`。

## 5. Population Hi-C

来源是 `data/PGP1_Fibroblast/PGP1_Fibroblast_mega/PGP1_Fibroblast_mega_hg38.mcool` 的 1 Mb 层。只保留 chr1–22、X、Y，不含 430 条 alt/random 序列。上三角 raw count 总和是 1,948,854,976。这比全基因组 1,950,052,530 少掉的是非主染色体接触。

| 文件 | 分辨率 | bin 数 | 归一化 |
|---|---:|---:|---|
| `hic/matrix_1mb_raw.npz` | 1 Mb | 3,102 | 未归一化 count |
| `hic/matrix_5mb_raw.npz` | 5 Mb | 631 | 由 1 Mb raw count 加总，没有重新 balance |
| `hic/matrix_10mb_raw.npz` | 10 Mb | 322 | 同上 |
| `hic/matrix_1mb_cooler_balance.npz` | 1 Mb | 3,102 | `count * weight_i * weight_j`，任一 weight 非有限则为 NaN |

5 Mb 和 10 Mb 没有单独的 cooler weight。保存的 float32 总和与 1 Mb 相差 128 个 count，是精度舍入，不是另一套过滤。

每个 npz 还有 `chrom, start, end, mask_any_finite_weight, weight_finite_fraction`。1 Mb 的 mask 是该 bin 的 cooler `weight` 是否有限，3,102 个里 90.2% 为真。粗 bin 的 mask 表示它包含的 1 Mb bin 里是否至少有一个 weight 有限，并另存这个比例。

`hic/chromosome_pair_stats.csv` 给出每个分辨率、每对染色体的 raw count 总和、bin 数、染色体长度、全部 bin 对数量、weight 有效 bin 对数量，以及 count 除以这两种机会数。chr1 在 1 Mb 的 cis raw sum 是 117,250,800，对应 31,125 个 bin 对，平均每个可能 bin 对 3,767。chr1–chr2 的 raw sum 只有 8,065,276，但可能的 bin 对有 60,507 个，平均 133。raw sum 更大并不表示两条染色体靠得更近；长染色体有更多 bin 对。

`hic/cis_distance_decay.csv` 按染色体和基因组距离统计。距离是 bin `start` 的差。1 Mb 上 chr1 的每对平均 count 从 0–1 Mb 的 224,798 降到 100–250 Mb 的 521。表里同时有 raw sum 和除以机会数之后的值。本轮没有把任何一项设成 per-cell constraint，也没有设权重。

## 6. 3D 可视化

静态图使用图像坐标，好和 mask 叠在一起：

- X、Y 用体素下标乘 0.108335 µm
- Z 用映射 B 的层号乘 0.4 µm

这不是把 `z_um` 改成 `voxel_z * 0.4`。原始 `z_um` 仍在 parquet 里。

- `prepared/pgp1/viz/fov018_cell001.png`
- `prepared/pgp1/viz/fov007_cell003.png`
- `prepared/pgp1/viz/fov025_cell005.png`

颜色区分染色体。圆点是 `mle_cluster = 1`，三角是 `2`，灰色叉是 `0`，没有被分进任何一个 homolog。灰色云是 nucleus mask 的抽样前景。

## 7. 仍存在的不确定性

- DAPI 的 35 层和测序体积的 9–16 层没有共同的 Z 原点。接口里明确写成 unresolved。
- 第 10 节看到的约 1 像素亮度偏移没有写进坐标。这里用的是官方整数映射。
- `chr_name` 里的 chrX/chrY 是长度对应，不是 IDR 脚本里的单独列。
- 46.3% 的有效 anchors 没有 `mle_cluster`。chr19、chr21、chr22、chrY 全部未赋值。允许 1/2 交换后仍有 38 个 anchor 与 `cluster` 不一致。
- 5 Mb 和 10 Mb 只是 1 Mb raw count 的加总。粗尺度没有新的 balance。
- 染色体对的 raw count 受染色体长度和 bin 数影响，不能直接当成空间距离。
- fov025/cell005 的 held-out 只有 17.5%，因为多条染色体太稀，不能可靠留出。

## 8. 新增文件和命令

```text
/data/Joe/conda_envs/hic_env/bin/python analysis/prepare_reconstruction.py
```

脚本读取 `/tmp/idr0101_tables/fov##_data_table.csv` 和原始 TIFF、mcool，只写 `prepared/pgp1/`。

| 路径 | 作用 |
|---|---|
| `analysis/prepare_reconstruction.py` | 生成全部产物 |
| `prepared/pgp1/interface.py` | 读取 manifest、anchors、split 和 Hi-C |
| `prepared/pgp1/manifest.json` | 28 个细胞的文件路径和 shape |
| `prepared/pgp1/anchors_all.parquet` | 完整 anchor 表，无划分角色 |
| `prepared/pgp1/benchmark_splits.parquet` | 三个细胞的 train / held-out |
| `prepared/pgp1/benchmark_split_by_chromosome.csv` | 每条染色体的划分数量和过稀记录 |
| `prepared/pgp1/homolog_cell_chromosome.csv` | cell × chromosome 的两套标签 |
| `prepared/pgp1/homolog_territory_separation.csv` | 188 组 territory 质心距离 |
| `prepared/pgp1/homolog_by_chromosome.csv` | 按染色体汇总 |
| `prepared/pgp1/hic/matrix_1mb_raw.npz` | 1 Mb 未归一化矩阵 |
| `prepared/pgp1/hic/matrix_5mb_raw.npz` | 5 Mb raw 加总 |
| `prepared/pgp1/hic/matrix_10mb_raw.npz` | 10 Mb raw 加总 |
| `prepared/pgp1/hic/matrix_1mb_cooler_balance.npz` | 1 Mb cooler weight balance |
| `prepared/pgp1/hic/chromosome_pair_stats.csv` | 染色体对统计 |
| `prepared/pgp1/hic/cis_distance_decay.csv` | cis 距离衰减 |
| `prepared/pgp1/viz/*.png` | 三个细胞的 3D 图 |
| `prepared/pgp1/preparation_stats.json` | 本轮汇总数字 |

没有 commit，没有 push。
