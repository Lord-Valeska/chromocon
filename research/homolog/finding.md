# 28 细胞里，高置信同源标签没有配上靠得很近的两条同源

日期：2026-11-19。只读侧查。没有训练，没有读 held-out XYZ，没有改合同、`engine.py` 或检查点。坐标只用 Task1 FIT，`reports/task1/datasets/local_interpolation_v1/fit_xyz_task1.parquet`，7107 行，28 个细胞。标签只读 `prepared/pgp1/anchors_all.parquet` 的 `cluster` 和 `mle_cluster`，没有读它的 XYZ 列。

## 结论

没有。高置信的常染色体里，两条同源的质心距离最小是 **5.346 μm**。预先定的“很近”是质心 ≤ 2 μm，或者点到另一条同源的中位最近邻 ≤ 1 μm。126 条高置信染色体没有一条进这个范围。把仓库里较宽的置信门也算上，185 条里最近的质心仍是 4.801 μm。

质心落到 1.4 μm 的染色体存在，但第二套分类 `cluster` 整条都是 0，不能算高置信。

## 高置信怎么定

点上的 1 和 2 是发表定位表里的字段，不是亲本真值。一条常染色体要同时满足：

- `mle_cluster` 的 1 和 2 各至少 5 个 FIT 点
- `mle_cluster` 与 `cluster` 都在 {1, 2} 的点里，允许整条染色体对调之后，一致率 ≥ 0.95
- 对调之后，两条上各自至少 5 个点两边一致
- 未标注（`mle_cluster` = 0）不超过该染色体 FIT 点的一半
- 两边一致的点，基因组跨度各自至少 10 Mb

这比 `model/initialize.py` 里的 `_is_confident` 更严。那边是每边至少 3 个 `mle` 点、一致率 ≥ 0.8。两种门下面都没有“很近”的染色体。

604 个常染色体 cell×chr 里，代码门 185 条，上面这条高置信门 126 条。高置信质心的分位数是 5.346、7.218、8.584、11.143、13.350、18.778 μm。

## 最近的一条高置信染色体

`fov015/cell011` 的 chr8。一致率 1.0。FIT 上 `mle` 是 10 和 6，未标注比例 0.059。对调之后两边一致的点也是 10 和 6。质心距离 5.345704 μm，中位最近邻 4.378181 μm。两边基因组跨度 97,994,665 bp 和 90,858,755 bp。

全表准备阶段已经写好的 `prepared/pgp1/homolog_territory_separation.csv` 里，同样按一致率 ≥ 0.95、每边至少 5 个 `mle`、未标注不超过一半来筛，最近的是 `fov016/cell005` chr15，质心 4.950132 μm，一致率 1.0，`mle` 点数 5 和 6。这张表是当年对全部 valid anchor 算的摘要，包含后来划进 held-out 的点；这次没有重读那些坐标。4.95 μm 仍然远于 2 μm。

FIT 上这条 chr15 只有 4 和 5 个 `mle` 点，所以没进更严的 5 点门。它的 FIT 质心是 4.800712 μm，一致率同样是 1.0。

## 真正靠得很近的那条，置信不够

`fov019/cell006` chr14。FIT 16 个点，`mle` 是 11 和 5，没有未标注。只按 `mle` 算，质心 1.423919 μm，中位最近邻 1.831332 μm。准备表里同一条染色体 19 个 valid 点的质心是 1.258957 μm。

这 19 个点的 `cluster` 全部是 0，`n_both_assigned` 是 0。`mle` 分成了 1 和 2，`cluster` 没有给出 1/2。染色体级一致率不存在，`_is_confident` 不会把它标成 confident。

另外几条质心大约 2 μm 的也是同一情况：`fov019/cell005` chr3 的 FIT `mle` 质心 2.114 μm，`cluster` 22 个点全是 0；`fov024/cell002` chr10 的 FIT `mle` 质心 2.106 μm，两边都有赋值，但一致率只有 0.625。

## 文件

- `research/homolog/audit_close_homologs.py`
- `research/homolog/fit_cell_chromosome_distances.csv`
- `research/homolog/prep_all_valid_territory_summary.csv`
- `research/homolog/summary.json`

这些标签仍然不能拿去训练。发表流程可能在划分之前用过完整定位表，和 held-out 坐标是否独立仍是未知。
