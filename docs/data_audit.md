# 数据检查报告

检查日期：2026-10-12  
范围：仓库内已下载数据的定位、读取验证和整理。本轮没有做模型设计、训练或实验。  
仓库路径：`/data/projects/VirtualGenome/chromocon`  
代码仓库本身只有 `README.md`（内容为标题 `# chromocon`）。没有数据处理脚本、manifest 或数据说明。

## 结论

PGP1 imaging 和 PGP1 population Hi-C 都在本地，并且都能打开。它们目前不能组成「同一个细胞的 voxel volume + 带基因组身份的 3D anchors」。

- Imaging 在 `data/PGP1_Fibroblast/idr0101`。这是 9 个 FOV、28 个已经裁成单细胞的 3D TIFF。每个细胞有 18 个 cycle、4 个 channel 的体积，外加与 cycle 同形状的 binary nucleus mask。27 个细胞另有 35 层的 `stain_dapi` 和 `stain_hyb`。这些是强度体积，不是点坐标表。
- 本地没有任何 decoded reads、染色体号、基因组坐标、比对质量或 anchor 表。因此不能统计每个细胞的 anchor 数量，也不能做 100 kb–5 Mb 的 bin coverage。cycle 图像里的稀疏荧光点没有基因组身份，不能当成 spatial anchors。
- PGP1 Hi-C 在 `data/PGP1_Fibroblast/PGP1_Fibroblast_mega`。它是一份群体接触矩阵，不是单细胞矩阵。格式是 hg38 multi-resolution `.mcool`，另有一份 1 Mb 接触表 parquet。原始 `.hic` 不在仓库里。
- 文件内部没有 GM23248、PGP1f、passage、培养批次或 cell-cycle 字段。`PGP1_Fibroblast` 只出现在目录名和 parquet 的 `barcode` 字符串里。
- 仓库里还有三套不属于 PGP1 的数据：RPE-1 FISH 图像（idr0123，约 366 GiB）、RPE1 population Hi-C，以及 HFF-hTERT 的 Hi-C 和一份 DNA FISH TIFF。

## 1. 文件清单

统计方式：`os.walk` 只读取文件大小，不把图像读入内存。空文件 0 个。没有 `.partial`、`.crdownload`、`.tmp`。没有 ND2、Zarr、NPY、NPZ、HDF5 图像、`.hic`、`.cool`（单分辨率）、`.pairs`、`.bam`、`.fastq`、`.bed` 或 `.csv`。

| 数据集 | 本地路径 | 文件数 | 体积 | 主要格式 | 和 PGP1 的关系 |
|---|---|---:|---:|---|---|
| PGP1 IGS 单细胞体积 | `data/PGP1_Fibroblast/idr0101` | 2,100 | 0.671 GiB | TIFF | 本轮 imaging 主体 |
| PGP1 population Hi-C | `data/PGP1_Fibroblast/PGP1_Fibroblast_mega` | 5 | 4.811 GiB | mcool、parquet、log | 本轮 Hi-C 主体 |
| RPE-1 FISH，20211026 | `data/RPE_1/idr0123/20211026-ftp` | 1,482 | 182.945 GiB | TIFF、OME XML、txt | 另一细胞系 |
| RPE-1 FISH，20211028 uncorrected | `data/RPE_1/idr0123/20211028-ftp` | 1,422 | 182.945 GiB | TIFF | 上一套的并行图像树 |
| RPE1 population Hi-C | `data/RPE_1/RPE1_WT` | 5 | 2.295 GiB | mcool、parquet、log | 另一细胞系 |
| HFF-hTERT Hi-C | `data/HFF_hTERT/4DN_4DNES9L4AK6Q_HiC_Finn2019` | 2 | 8.055 GiB | mcool、parquet | 另一细胞系 |
| HFF DNA FISH | `data/HFF_hTERT/4DN_4DNESFJW5W9I_DNA_FISH` | 1 | 0.063 GiB | 扩展名 `.flex`，内容是 TIFF | 另一细胞系 |

合计 5,017 个文件，409,938,654,643 字节（约 381.8 GiB）。

扩展名按体积：`.tif` 4,944 个、366.56 GiB；`.mcool` 3 个、15.14 GiB；`.flex` 1 个、64.93 MiB；`.parquet` 3 个、26.18 MiB；`.ome` 9 个；`.log` 4 个；`.txt` 53 个。

PGP1 imaging 的文件大小：

| 类别 | 数量 | 最小 | 中位 | 最大 |
|---|---:|---:|---:|---:|
| `cy##_ch##.tif` | 2,016 | 159 KB | 275 KB | 776 KB |
| `seg_nucleus.tif` | 28 | 274 KB | 328 KB | 518 KB |
| `stain_dapi.tif` | 27 | 1.64 MB | 2.38 MB | 3.84 MB |
| `stain_hyb.tif` | 27 | 1.28 MB | 1.89 MB | 3.06 MB |
| `018-all-r00-r1.tif`、`r2.tif` | 各 1 | 1.90 MB、2.33 MB | 同左 | 同左 |

2,100 个 PGP1 TIFF 的 MD5 全部不同，没有重复文件。RPE 图像是固定尺寸的未压缩栈，相同字节数只说明几何相同，不说明内容相同。366 GiB 没有做全量两两 MD5；抽样见第 6 节。

本地没有 README、manifest 或 channel legend。PGP1 与 RPE1 Hi-C 目录里只有处理日志。RPE FISH 有 9 个 companion OME 和 3 个色差校正日志。

## 2. PGP1 3D voxel imaging

目录名是 `idr0101`。公开 IDR 页面把 idr0101 对应到 Payne 等 2021 年的 in situ genome sequencing，experiment A 为 PGP1f 成纤维细胞。这是对目录名的外部检索，TIFF 头里没有 study、细胞系或 accession 字段。

本地内容和 IDR 原始 FOV 不是同一层数据。IDR studies 页列出的 experiment A 原始尺寸是 788 × 786 × 20 × 6 × 15，共 156 张图。这里是 28 个更小的单细胞裁剪，cycle 轴是 18 而不是 15，channel 文件是 4 个而不是 6。没有 Zarr，也没有把裁剪放回 FOV 的 translation。相对完整 IDR 提交，这是一份没有 manifest 的子集，完整程度未验证。

### 2.1 目录怎么组织

```
idr0101/
  fovXXX/
    cellYYY/
      cy01_ch01.tif ... cy18_ch04.tif
      seg_nucleus.tif
      stain_dapi.tif
      stain_hyb.tif
```

| FOV | 细胞目录 | 每个 FOV 的细胞数 |
|---|---|---:|
| fov007 | cell003, cell005, cell010, cell012, cell013, cell014 | 6 |
| fov015 | cell011 | 1 |
| fov016 | cell001, cell002, cell005, cell008 | 4 |
| fov018 | cell001, cell007, cell009 | 3 |
| fov019 | cell003, cell005, cell006, cell007, cell008 | 5 |
| fov020 | cell006 | 1 |
| fov022 | cell001, cell003, cell004 | 3 |
| fov024 | cell001, cell002, cell004 | 3 |
| fov025 | cell001, cell005 | 2 |

合计 9 个 FOV、28 个细胞目录。FOV 编号和 cell 编号都有空号，说明这是从更大集合里抽出来的，但本地没有被排除细胞的清单。没有 FOV 级原始大图。同一个 FOV 里的多个细胞已经是各自独立的裁剪，文件里没有该裁剪在 FOV 中的偏移，不能拼回一张共同画布。

28 个目录都能单独取出一套 3D 体积。每个细胞的 72 个 cycle 文件形状一致，并且和该细胞的 `seg_nucleus.tif` 一致。

`fov018/cell001` 没有 `stain_dapi.tif` 和 `stain_hyb.tif`，代替它们的是 `018-all-r00-r1.tif` 和 `018-all-r00-r2.tif`。二者都是 35 × 185 × 208，XY 与该细胞的 cycle 体积相同。`r1` 的强度范围和轴向分布接近其他细胞的 `stain_hyb`，`r2` 接近 `stain_dapi`。文件名本身没有写成 stain。

### 2.2 体积形状、轴和数据类型

2,100 个 TIFF 全部用 tifffile 打开，失败 0 个。每个文件是一个 series，压缩为 PackBits（32773），光度解释 BlackIsZero，dtype `uint16`。tifffile 给出的轴代码是 `IYX`：`ImageWidth` 是 X，`ImageLength` 是 Y，第一维是 IFD 页数。文件没有把这一维命名为 Z，也没有 OME 或 ImageJ 元数据。

channel 和 cycle 已经拆成不同文件，所以页轴是每个 channel/cycle 内部剩下的堆叠维。在这个前提下，它就是该裁剪的 Z。不能把 4 个 channel 或 18 个 cycle 再当成 Z。

同一细胞内，18 × 4 个 cycle 文件的页数、Y、X 完全相同，每个文件内部各页的 XY 也相同。不同细胞的 XY 和 Z 不同。

| 量 | 范围 |
|---|---|
| cycle / seg 的 Z | 9–16。分布：9 有 1 个细胞，11 有 4 个，12 有 6 个，13 有 8 个，14 有 1 个，15 有 6 个，16 有 2 个 |
| Y | 154–249 |
| X | 144–254 |
| DAPI 与 hyb 的 Z | 有这两个文件的 27 个细胞全部是 35，XY 与该细胞 cycle 体积相同 |

| FOV | cell | cycle (Z, Y, X) | seg Z | DAPI Z | hyb Z |
|---|---|---|---:|---:|---:|
| fov007 | cell003 | 12, 163, 211 | 12 | 35 | 35 |
| fov007 | cell005 | 12, 173, 203 | 12 | 35 | 35 |
| fov007 | cell010 | 12, 169, 191 | 12 | 35 | 35 |
| fov007 | cell012 | 12, 219, 190 | 12 | 35 | 35 |
| fov007 | cell013 | 15, 210, 174 | 15 | 35 | 35 |
| fov007 | cell014 | 15, 181, 205 | 15 | 35 | 35 |
| fov015 | cell011 | 13, 212, 160 | 13 | 35 | 35 |
| fov016 | cell001 | 14, 189, 157 | 14 | 35 | 35 |
| fov016 | cell002 | 16, 154, 239 | 16 | 35 | 35 |
| fov016 | cell005 | 13, 198, 229 | 13 | 35 | 35 |
| fov016 | cell008 | 15, 184, 189 | 15 | 35 | 35 |
| fov018 | cell001 | 13, 185, 208 | 13 | 无 | 无 |
| fov018 | cell007 | 15, 193, 183 | 15 | 35 | 35 |
| fov018 | cell009 | 12, 179, 199 | 12 | 35 | 35 |
| fov019 | cell003 | 13, 210, 209 | 13 | 35 | 35 |
| fov019 | cell005 | 13, 223, 144 | 13 | 35 | 35 |
| fov019 | cell006 | 15, 209, 200 | 15 | 35 | 35 |
| fov019 | cell007 | 13, 210, 196 | 13 | 35 | 35 |
| fov019 | cell008 | 15, 207, 187 | 15 | 35 | 35 |
| fov020 | cell006 | 13, 199, 217 | 13 | 35 | 35 |
| fov022 | cell001 | 9, 214, 183 | 9 | 35 | 35 |
| fov022 | cell003 | 12, 198, 174 | 12 | 35 | 35 |
| fov022 | cell004 | 16, 249, 221 | 16 | 35 | 35 |
| fov024 | cell001 | 11, 191, 175 | 11 | 35 | 35 |
| fov024 | cell002 | 11, 168, 218 | 11 | 35 | 35 |
| fov024 | cell004 | 11, 232, 179 | 11 | 35 | 35 |
| fov025 | cell001 | 13, 195, 153 | 13 | 35 | 35 |
| fov025 | cell005 | 11, 218, 254 | 11 | 35 | 35 |

### 2.3 分辨率和配准

TIFF 的 `XResolution` / `YResolution` 全是 72/1，`ResolutionUnit` 是 inch。这是未校准的默认标签。按 72 dpi 换算大约是 353 µm/像素，和大约 200 像素宽的核裁剪不相称，不能当作显微镜像素尺寸。没有 z-spacing，没有 µm 单位。本地不能得到 X/Y/Z 的物理分辨率。

18 个 cycle 在每个细胞内形状相同。这只说明它们被存成了同一裁剪网格。文件里没有变换矩阵，也没有 “已配准” 标记。`fov007/cell003` 上，`cy01_ch01` 与 `cy02_ch01`、`cy18_ch01` 的相关系数大约是 0.27 和 0.29，四个 channel 之间大约是 0.09–0.20。它们不是彼此的拷贝，也不能由此证明 cycle 之间已经完成配准。

DAPI/hyb 是 35 层，cycle/mask 是 9–16 层，XY 相同。没有索引说明 35 层里的哪一层对应 cycle 体积的哪一层。

### 2.4 各文件实际测到什么

全部 2,100 个数组都读过。数值是 `uint16`，最小值 0，最大值远低于 65535。没有浮点归一化，也没有归一化参数。

| 类别 | 文件数 | 强度中位数：min / max / mean / 零值比例 / p50 / p99 | 全体最大值 |
|---|---:|---|---:|
| cycle ch01 | 504 | 0 / 1006.5 / 4.32 / 0.818 / 0 / 95 | 2246 |
| cycle ch02 | 504 | 0 / 1006.5 / 4.38 / 0.792 / 0 / 95 | 2246 |
| cycle ch03 | 504 | 0 / 1006.5 / 4.48 / 0.761 / 0 / 95 | 2246 |
| cycle ch04 | 504 | 0 / 1006.5 / 4.45 / 0.776 / 0 / 95.5 | 2246 |
| stain_dapi | 27 | 0 / 11056 / 1023 / 0.088 / 321 / 7306 | 26549 |
| stain_hyb | 27 | 0 / 1121 / 4.15 / 0.416 / 1 / 87 | 1540 |
| seg_nucleus | 28 | 0 / 1 / 0.34 / 0.66 / 0 / 1 | 1 |

四个 cycle channel 的边际分布很接近，但 28 个细胞里 72 个 cycle 文件的 MD5 都互不相同，数组也不相等。相似的中位数不是重复文件造成的。

从强度形态可以直接区分两类测量：

- `stain_dapi` 填充核体积，零值大约 9%，p99 在数千。抽样细胞的轴向平均在中间层面达到峰值，最后几层仍高于 0。这是核/DNA 染色体积，可以作为 chromatin morphology 的观测。它不是 18 个测序 cycle 的一员。
- `cy##_ch##` 大约 76%–82% 的体素为 0，p50 为 0，均值约 4。这是稀疏荧光，形态上像测序或点状信号。本地文件没有碱基、荧光团或基因组坐标的对应表，不能解释成 chromatin density，也不能解释成已经解码的 reads。
- `stain_hyb` 同样稀疏，但是 35 层，和 DAPI 共享 XY。文件名表示杂交染色。它不是 cycle 信号，也没有基因组坐标。
- `seg_nucleus.tif` 每个细胞都有。取值只有 0 和 1，一个前景标签。前景比例中位数 0.34，范围大约 0.24–0.42。形状与 cycle 体积相同，与 35 层 DAPI 不同。多数细胞的首尾若干层前景为 0，体积里包含空白层。

channel 含义在本地没有图例。文件布局是 18 cycle × 4 channel，加上单独的 DAPI。这和多轮四通道成像的存放方式一致，但 ch01–ch04 各自对应哪种荧光或哪个碱基，本地无法确定。

### 2.5 Genomic spatial anchors

仓库里不存在下列任何一种：

- decoded reads
- 每条 read 的染色体
- genomic coordinate 或 interval
- read 的 x、y、z
- mapping quality 或 confidence
- 测序比对参考基因组
- 图像配准变换
- 把 spot 连到基因组位置的表

因此下面这些关系统计现在都无法计算：每个细胞的 anchor 数（min / median / mean / max）、每个细胞覆盖的染色体数、每条染色体的 anchor 数、100 kb、250 kb、500 kb、1 Mb、5 Mb 的 bin coverage，以及同一 bin 内多个 anchors 的比例。

可以建立的关系只有：

```
fov_id, cell_id  ->  该目录下的 voxel volumes 和 nucleus mask
```

不能建立：

```
cell_id  ->  [(chromosome, genomic_position, x, y, z, confidence), ...]
```

细胞 ID 来自目录名。同一个目录里的 cycle、mask 和 stain 文件共享 XY，cycle 与 mask 还共享 Z。这是文件组织上的对应，不是基因组 anchor 的对应。

## 3. PGP1 population Hi-C

### 3.1 来源里本地能确认的部分

文件：

- `PGP1_Fibroblast_mega_hg38.mcool`，4.9 GB，HDF5，创建于 2026-10-07，cooler 0.10.4
- `PGP1_Fibroblast_mega_contacts.parquet`，7.4 MB
- `logs/HiCLift.log`、`logs/hic_to_cool.log`、`logs/validation.txt`

处理日志写的是：

1. 上游输入是一份 `.hic` 的 `observed NONE` 计数。validation 用 chr1–22、X、Y，在 2.5 Mb 上得到 1,950,088,693 条接触。这个 `.hic` 不在本仓库。
2. 先写成 `hg19_5kb.cool`。日志里的完成行：nnz 1,146,200,730，sum 1,950,088,693。该 cool 文件也不在本仓库。
3. HiCLift 用 `hg19ToHg38.over.chain.gz`，从 hg19 lift 到 hg38。1,950,052,530 / 1,950,088,693 条接触唯一落到目标基因组。保留比例是 0.999981；日志里的 `1.0000` 是四舍五入。
4. cooler 在 2.5 Mb、1 Mb、500 kb、250 kb、100 kb、50 kb、25 kb、10 kb、5 kb 生成 mcool。

mcool 的 5 kb 层自带 `genome-assembly = hg38`。更粗的层这个字段是 `unknown`，但染色体长度和 5 kb 层一致。实测 `chr1 = 248,956,422`，`chrX = 156,040,895`，`chrY = 57,227,415`，`chrM = 16,569`。这是 hg38 长度，不是 hg19 的 chr1 249,250,621。

本地没有 sample ID、SRA/GEO/4DN accession、生物学重复编号、酶、测序方式、培养条件、passage 或 cell cycle。目录名和 parquet 的 `barcode` 值是 `PGP1_Fibroblast_mega`。文件内没有字符串 `GM23248` 或 `PGP1f`。细胞系是否为 PGP1 fibroblast / GM23248，不能从文件内容核验。`mega` 是否合并了多个重复，日志没有列出输入重复，也未验证。

### 3.2 矩阵是否可读

`cooler.Cooler` 能打开全部 9 个分辨率。`format` 是 `HDF5::MCOOL` version 2，每个分辨率是 Cooler format version 3。`storage-mode` 是 `symmetric-upper`：`bin1_id <= bin2_id`，对角线保留，cis 和 trans 各记一次。

| 分辨率 | bins | nnz | count 总和 | `weight` 有限值比例 |
|---:|---:|---:|---:|---:|
| 5 kb | 642,098 | 1,147,577,355 | 1,950,052,530 | 0.856 |
| 10 kb | 同结构，未逐项展开 | | 1,950,052,530 | |
| 25 kb | | | 1,950,052,530 | |
| 50 kb | | | 1,950,052,530 | |
| 100 kb | 32,351 | 299,174,959 | 1,950,052,530 | 0.856 |
| 250 kb | | | 1,950,052,530 | |
| 500 kb | | | 1,950,052,530 | |
| 1 Mb | 3,583 | 4,276,640 | 1,950,052,530 | 0.791 |
| 2.5 Mb | 1,690 | 724,935 | 1,950,052,530 | 0.683 |

5 Mb 和 10 Mb 没有存成独立分辨率。1 Mb 和 2.5 Mb 的像素可以继续合并，所以这两档可以计算，本轮没有另存。

bins 列是 `chrom, start, end, weight`。坐标是 0-based、半开区间：chr1 的前三个 5 kb bin 是 `[0, 5000)`、`[5000, 10000)`、`[10000, 15000)`。pixels 列是 `bin1_id, bin2_id, count`。`count` 为 int32，最小值 1，没有 0，没有负数，没有 NaN。1 Mb 的最大值是 459,734；2.5 Mb 的最大值是 909,515。

`weight` 是 cooler 用来做 `balance=True` 的那一列。没有名为 KR、VC、VC_SQRT 或 observed/expected 的列。5 kb 上 `weight` 的有限值中位数是 0.0127，范围约 1.4e-5 到 13.0。chr1–22、X、Y 的 5 kb bins 共 617,665 个，其中 11.1% 的 `weight` 是 NaN。1 Mb 的 canonical bins 共 3,102 个，9.8% 的 `weight` 是 NaN。`matrix(balance=False).fetch("chr1:0-20,000,000")` 在 1 Mb 返回 20×20 的有限矩阵；`balance=True` 的同一区域有 19% NaN。NaN 来自 balance mask，不是 count 里的 NaN。

染色体：455 条。chr1–22、X、Y 都在，命名带 `chr` 前缀。另外有 `chrM` 和 430 条 alt / random / fix，非主染色体序列总长 120,999,704 bp。1 Mb 上，两端至少有一端落在这 24 条主染色体之外的接触总和是 1,197,554，约占全部接触的 0.061%。

1 Mb 上没有正接触记录的主染色体 bin 有 188 / 3,102（6.1%）。按染色体计，空 bin 较多的是 chrY 31、chr1 20、chr15 19、chr14 19、chr13 18、chr9 16、chr22 14、chr21 9。这是稀疏矩阵里未存储正计数的 bin，不等同于 `weight` 为 NaN 的集合。100 kb 的 nnz 约 2.99 亿，没有把像素整表读入内存，所以这一档的空 bin 数没有算。

1 Mb 接触，symmetric-upper，总和与各分辨率一致：

| 范围 | count 总和 | 占全部 |
|---|---:|---:|
| cis | 1,353,976,750 | 0.694 |
| trans | 596,075,780 | 0.306 |
| chr1，含与 chr1 有关的 trans | 209,189,346 | |
| chr1 cis | 117,250,800 | |
| chrX，含相关 trans | 66,065,837 | |
| chrX cis | 36,087,277 | |
| chrY，含相关 trans | 7,139,863 | |
| chrY cis | 2,394,291 | |
| chr21 cis | 14,225,631 | |

chr1 的 1 Mb cis 距离衰减（接触总和）：

| 基因组距离 | 像素数 | count 总和 |
|---|---:|---:|
| [0, 1) Mb | 229 | 55,974,681 |
| [1, 5) Mb | 893 | 23,854,562 |
| [5, 10) Mb | 1,075 | 6,275,001 |
| [10, 20) Mb | 2,002 | 8,242,383 |
| [20, 50) Mb | 5,236 | 11,688,474 |
| [50, 100) Mb | 6,725 | 5,389,453 |
| [100, 250) Mb | 10,175 | 5,826,246 |

近距离接触高于远距离。2.5 Mb 上同一条染色体的衰减方向相同；该分辨率的 [0, 1) Mb 一档只包含对角线。

parquet 有 4,276,640 行，与 1 Mb nnz 相同。列是 `barcode, chrom1, bin1, chrom2, bin2, n`。抽样行的 `barcode` 全是 `PGP1_Fibroblast_mega`，`bin1` 取 0、1000000、2000000，与 1 Mb bin 起点一致。这是同一份群体矩阵的 1 Mb 导出，不是 reads，也不是单细胞接触。

### 3.3 粗粒度量能不能从现有文件得到

| 量 | 条件 |
|---|---|
| 染色体对接触矩阵 | 有。1 Mb 和 2.5 Mb 含 cis 与 trans，chr1–22、X、Y 都有计数。5 kb 也有，但 nnz 为 11.5 亿，不适合整表载入。 |
| cis / trans 分布 | 有，已在 1 Mb 算出。各分辨率的 count 总和相同，比例不随分辨率改变。 |
| 基因组距离衰减 | 有。chr1 的 1 Mb cis 已算出。其他染色体可以用同样的像素表计算。 |
| 1 Mb 粗矩阵 | 已存储。 |
| 5 Mb、10 Mb 粗矩阵 | 未存储。可由 1 Mb 像素合并，本轮没有生成。 |
| compartment 的低频模式 | 特征向量没有预计算。100 kb、250 kb、500 kb、1 Mb 的 cis 计数存在，具备计算输入。本轮没有做。 |
| 染色体尺度的相互作用偏好 | trans 像素存在，可以按染色体对汇总。本轮只给了 chr1、chrX、chrY、chr21 的边际和 cis。 |

这些统计描述的是这一份群体矩阵。它们不说明这些模式是否应当约束每一个单细胞。

## 4. Imaging 与 Hi-C 是否对得上

| 属性 | PGP1 imaging | PGP1 Hi-C | 核对结果 |
|---|---|---|---|
| 物种 | TIFF 头无物种字段。目录名 `idr0101` 在外部 IDR 对应人类 IGS | 染色体名和长度是人类 hg38 | 两边都没有文件内的物种字段。Hi-C 的参考基因组是人类。Imaging 的人类属性来自目录名的外部检索 |
| 细胞系 | 目录名 `PGP1_Fibroblast`。外部 idr0101 experiment A 是 PGP1f | 目录名和 parquet barcode 是 `PGP1_Fibroblast_mega`。文件内无 PGP1f / GM23248 | 未验证。不能仅凭目录名认定是 GM23248 |
| Donor | 无 | 无 | 未验证 |
| 基因组版本 | 无基因组坐标 | 矩阵为 hg38；上游日志记录来自 hg19，再 lift 到 hg38 | Imaging 侧无可比较的坐标 |
| 染色体命名 | 无 | `chr1` 这种带前缀的名字 | 无可比较对象 |
| 坐标约定 | 无基因组坐标。图像 XY 是像素，Z 是页号，且无物理间距 | bin 为 0-based 半开区间 | 两套坐标现在不能对齐 |
| 性染色体 | 无按染色体的测量 | chrX、chrY 的 bin 和接触都在。chrY cis 为 2,394,291 | 只说明 Hi-C 参考基因组含 Y，并且这份矩阵在 chrY 上有 cis 接触。不能用它证明 donor |
| 实验条件 | 无培养条件字段 | 无 | 未验证 |
| Passage | 无 | 无 | 未验证 |
| Cell cycle | 无 | 无 | 未验证 |
| 是否 same-cell | 细胞 ID 是 `fovXXX/cellYYY` | 唯一 barcode 是数据集名 | 不是 same-cell。群体矩阵不能对应到这 28 个细胞核 |
| 培养批次 | 无 | 无。日志也没有生物学重复列表 | 不能判断是同一批次还是独立批次 |

当前可以连在一起的只有：一组单细胞 3D 强度体积，和一份单独的群体 Hi-C。缺的是每个成像细胞的 genomic anchors。没有 anchors 时，Hi-C 不能落到这些 voxel 的基因组位置上。

## 5. 其他数据

这些目录不应当并进 PGP1。

### 5.1 RPE-1 FISH，`idr0123`

目录名 `idr0123` 在外部对应 Mota 等 2022 年 Scientific Data 的 hTERT RPE-1 combinatorial miFISH / iFISH。本地 OME 与论文描述的通道和像素尺寸一致，但 TIFF 头本身没有细胞系字段。

20211026 是带 companion OME 的一套。每个 FOV 是 1024 × 1024 的多 Z 栈，每个荧光通道一个 TIFF，不是单细胞裁剪，也没有 nucleus mask。OME 记录 XY 像素 0.129780110998775（与 Dataset5 的 `dapi_*.txt` 一致，单位 µm），Z 间距 0.2。dtype `uint16`，未压缩。抽样文件的页数与 OME 的 SizeZ 一致：Dataset1 的 `dapi_001.tif` 为 95 页，`Cy5_011.tif` 为 51 页，Dataset2 为 81 页，Dataset5 为 61 页。

| 数据集 | OME 图像数 | 通道 | Z | TIFF 数 | OME 引用是否都在磁盘上 |
|---|---:|---|---|---:|---|
| Dataset1 miFISH chr2 rep1 | 25 | 7：AF488, AT542, AF594, AT647N, AF700, AF790, DAPI | FOV 001–010 为 95；011–025 为 51 | 175 | 175/175 |
| Dataset2 miFISH chr2 rep2 | 19 | 同上 7 通道 | 81 | 133 | 133/133，另有 `cc_log.txt` |
| Dataset3 双色探针 AF594-AF488 | 7 | 5：无 AF700、AF790 | 51 | 35 | 35/35，另有 `cc_log.txt` |
| Dataset4 双色探针 AT647N-AT542 | 10 | 5 | 51 | 50 | 50/50，另有 `cc_log.txt` |
| Dataset5 iFISH chr1 rep1 | 50 | 7 | 61 | 350 | 见下方 manifest 问题；另有 48 个 `dapi_*.txt` |
| Dataset6 iFISH chr2 rep1 | 7 | 7 | 81 | 49 | 49/49 |
| Dataset7 iFISH chr2 rep2 | 50 | 7 | 71 | 350 | 同 Dataset5 的 manifest 问题 |
| Dataset8 iFISH chr10 rep1 | 30 | 7 | 51 | 210 | 同 Dataset5 的 manifest 问题 |
| Dataset9 iFISH chr10 rep2 | 10 | 7 | 81 | 70 | 70/70 |

文件名通道前缀是 `a488`、`tmr`、`a594`、`Cy5`、`a700`、`ir800`、`dapi`。每个 FOV 的通道文件是齐的。

Dataset5、7、8 的 companion OME 把图像 `028` 的 DAPI 文件写成了 `dapi_003.tif`，因此 `dapi_003.tif` 被引用两次。磁盘上的 `dapi_028.tif` 存在，但没有被 OME 引用。图像文件本身在，manifest 有这一处错误。

Dataset5 的 48 个 txt 只重复了 OME 里的物理像素尺寸，不是 spot 坐标。FOV 027 和 046 没有 txt，对应的 TIFF 在。

`cc_log.txt` 只在 Dataset2、3、4。打开的 Dataset2、3 日志来自 `df_cc_apply_image_folder`，DOTTER 0.648（2019-08-30）和 0.662（2020-04-23）。这是色差校正日志，不是点坐标表。

`20211028-ftp/uncorrected_images` 有 Dataset1–9，TIFF 数与 20211026 相同，文件名相同，总体积也同为 182.945 GiB。抽样 MD5：Dataset1 `dapi_001`、Dataset2 `dapi_001`、Dataset3 `dapi_001`、Dataset7 `dapi_050`、Dataset9 `ir800_003` 与 20211026 相同；Dataset1 `Cy5_011`、Dataset2 `Cy5_001`、Dataset3 `a488_001`、Dataset4 `tmr_001`、Dataset5 `a488_010` 不同。两套树不是完全拷贝。未对 1,422 对文件全部做 MD5。

这套数据是选定染色体位点的 FISH 视野，不是全基因组 chromatin density 体积。本地没有点坐标表，所以即使实验设计针对 chr1、chr2 或 chr10，现在也不能从仓库里读出每个 locus 的 3D 坐标。

### 5.2 RPE1 population Hi-C

路径 `data/RPE_1/RPE1_WT`。处理链与 PGP1 平行：hg19 5 kb cool 来自 `.hic` 的 `observed NONE`，再 lift 到 hg38。上游接触 1,067,318,856，lift 后 1,067,299,689。原始 `.hic` 不在仓库。mcool 创建于 2026-10-07，cooler 0.10.4。分辨率与 PGP1 相同，5 kb–2.5 Mb，没有 5 Mb 和 10 Mb。`chr1` 长度同样是 248,956,422。455 条染色体，其中 430 条非主序列。5 kb nnz 520,309,077。

1 Mb：cis 864,697,103（0.810），trans 202,602,586。chrY cis 只有 52,662，chrY 相关接触合计 498,742。`weight` 列存在；5 kb 有限值比例 0.857。1 Mb 空的主染色体 bin 也是 188 个，而且和 PGP1 的 188 个区间完全相同。两份矩阵的 lift 日志使用同一个 `hg38.chrom.sizes` 路径。空 bin 集合相同，更符合共同的参考基因组分 bin，而不是两份实验共享生物学缺失。没有逐 bin 去对参考基因组的 N 区。

文件内没有 RPE1 的 accession、重复、passage 或 WT 处理记录。`RPE1_WT` 是目录名和 parquet barcode。

### 5.3 HFF-hTERT Hi-C

路径 `data/HFF_hTERT/4DN_4DNES9L4AK6Q_HiC_Finn2019`。文件名含 4DN 实验集 `4DNES9L4AK6Q` 和文件 `4DNFIMDOXUT8`。外部 4DN 页面把该实验集记为 Finn 等 2019 年 HFF-hTERT dilution Hi-C。mcool 由 cooler 0.7.6 于 2018-03-02 生成，`genome-assembly` 字段是 `unknown`。实测只有 24 条染色体，`chr1 = 248,956,422`，因此长度上是 hg38，不含 alt contigs。

分辨率：1 kb、2 kb、5 kb、10 kb、25 kb、50 kb、100 kb、250 kb、500 kb、1 Mb、2.5 Mb、5 Mb、10 Mb。5 kb nnz 538,888,113，各分辨率 count 总和 760,116,700。bins 列有 `KR`、`VC`、`VC_SQRT` 和 `weight`，四列不是同一组数。5 kb 上 KR 有限值比例 0.873、中位数约 0.99；VC 和 VC_SQRT 没有 NaN，但含 0；`weight` 有限值比例 0.738、中位数约 0.022。没有单独的 observed/expected 矩阵。count 同样是上三角、最小值为 1。

1 Mb：cis 432,761,307（0.569），trans 327,355,393。chrY cis 693,606。主染色体空 bin 142 / 3,102，其中 141 个也空在 PGP1 里。`balance=True` 可读，抽样区域含 NaN。

parquet 4,312,025 行，等于 1 Mb nnz，barcode 为 `HFF_hTERT_4DNFIMDOXUT8`。

### 5.4 HFF DNA FISH

`4DNFI2VH2VA2.flex` 的扩展名是 flex，`file` 和 tifffile 都把它识别为 TIFF。一个 series，28 × 930 × 1306，`uint16`，未压缩，无 ImageJ / OME 描述。没有点坐标、探针名或细胞系字段。实验内容只存在于目录名中的 `4DNESFJW5W9I` 和文件名中的 `4DNFI2VH2VA2`，本轮没有用这些文件内部的信息去补实验设计。

## 6. 本轮执行的检查

成功：

- 全库 `os.walk` 计数和体积；扩展名汇总；空文件检查。
- PGP1 全部 2,100 个 TIFF：tifffile 读头，再 `imread` 计算 min、max、mean、分位数和零值比例。0 个读取失败。
- 28 个 mask 的唯一值、前景比例和逐层前景。
- 每个细胞 72 个 cycle 文件的 MD5，以及全部 2,100 个文件的 MD5。
- 三个 mcool：`cooler.fileops.list_coolers`、`Cooler.info`、染色体长度、bins/pixels 列名。1 Mb 和 2.5 Mb 像素全量读入。5 kb 和 100 kb 只读了 `weight` 和小范围 `fetch`，没有把 5 kb 的 11.5 亿像素载入内存。
- 三个 parquet：PyArrow schema、行数，以及每个文件的前 3 行。
- 9 个 RPE companion OME 与磁盘文件名对照。每个数据集至少打开一个 TIFF，Dataset1 额外打开了 51 层和 95 层各一个。
- 20211026 与 20211028 的 8 对抽样 MD5，另加 Dataset2 `Cy5_001` 和 Dataset3 `a488_001`。
- HFF `.flex` 用 tifffile 打开。

没有做：

- 100 kb 及更细 Hi-C 像素的全表扫描。
- RPE 1,422 对 corrected / uncorrected 文件的全量 MD5。
- 5 Mb、10 Mb 矩阵和 compartment 特征向量的实际计算。
- 任何模型、训练或 loss。

使用的程序：系统 Python 3.12 做目录统计；`/data/Joe/conda_envs/hic_env/bin/python` 中的 tifffile 2026.7.31、cooler 0.10.4、h5py 3.16.0、PyArrow 25.0.1、NumPy；以及 `file(1)`。

## 7. 对后续数据使用的直接限制

1. 28 个 PGP1 细胞各有一套 3D `uint16` 体积和 binary nucleus mask。DAPI 是 35 层的核染色体积，和 9–16 层的 cycle 体积没有逐层对应关系。物理像素尺寸缺失。
2. 四个 cycle channel 是稀疏荧光。没有解码表之前，它们不是 genomic anchors，也不是 chromatin density。
3. PGP1 Hi-C 是一份可读的 hg38 群体矩阵，含 raw counts 和部分有限的 cooler `weight`。它不是这 28 个细胞的接触，文件内也没有把目录名核实为 GM23248 的记录。
4. 要做「voxel 与基因组位置一致」的重建，还缺每个细胞的染色体、基因组坐标、空间坐标和 confidence，以及这些坐标所用的参考基因组。

## 8. Additional Data Discovery: /data/data/VirtualGenome/chromocon

本节补充第 7 节。新路径里找到了 IGS 的解码表和实验注释，也找到了一份名为 PGP1F mega 的 hg19 `.hic`。解码表还不能并到 `fovXXX/cellYYY` 的体积上；`.hic` 也还没有用接触数证实就是上一轮那份 mcool 的输入。没有改动任何数据文件。

### 8.1 Directory Comparison

两个路径都存在，在同一块 XFS（`/dev/nvme0n2`）上，inode 不同：

| 路径 | inode | 类型 |
|---|---:|---|
| `/data/projects/VirtualGenome/chromocon` | 19341352788 | 普通目录 |
| `/data/data/VirtualGenome/chromocon` | 28068198726 | 普通目录 |

`readlink -f` 没有把它们指到同一位置。新路径下 `find -type l` 没有 symlink。它们不是同一目录，也不是彼此的符号链接。

内容是互补的，不是同一份树的两个名字。

| | `/data/projects/.../chromocon/data` | `/data/data/.../chromocon` |
|---|---|---|
| PGP1 单细胞 TIFF | 有，9 个 FOV、28 个细胞、2,100 个文件 | 无 TIFF、无 ND2 |
| PGP1 IGS 注释 | 无 | 有 metadata、cell bounds、解码表 |
| PGP1 Hi-C | 只有 lift 之后的 hg38 mcool 和 parquet | 有 `GSE123552_PGP1F_mega_090118.hic`（25 GB）和 loop bedpe |
| RPE | idr0123 图像和 `RPE1_WT` mcool | `GSE71831` 的多份 `.hic` 和 lift 日志，没有 idr0123 图像 |
| HFF | 4DN mcool `4DNFIMDOXUT8` 和一份 `.flex` | `GSE107051` 的 cool/mcool，不是 4DN 那份文件 |

新路径合计约 71 GB。没有 README、下载脚本、`.py`、`.sh`、`.nd2`、`.ome`、`.json`、`.mat` 或 `.h5`。文本记录就是 IDR 注释、cell bounds、Hi-C 日志和 GEO 文件名。

### 8.2 Recovered Genomic Anchors

找到的解码表是：

`/data/data/VirtualGenome/chromocon/PGP1_Fibroblast/idr0101/metadata/Data_Table_Fibroblasts.csv`

36,602 行，列包括 `cell_id, amp_ind, x_um, y_um, z_um, region_size, hg38_chr, hg38_pos, umi_rol, purity_score, umi_seq, umi_cs, match_score, frag_len, hg38_ind, hamming_dist`。这是已经解码并对到 hg38 的 amplicon，不是原始荧光点。

| 项目 | 结果 |
|---|---|
| 全局 `cell_id` | 106 个，编号 1–106。列说明写的是 “Unique cell index from 1-106” |
| 每个 cell 的行数 | 最小 201，中位 328，平均 345.3，最大 728 |
| 其中 `hg38_chr` 1–24 且 `hg38_pos > 0` | 每个 cell 最小 150，中位 267.5，平均 280.3，最大 601 |
| 每个 cell 的 1–24 号染色体索引 | 最小 20，中位 23，平均 23.0，最大 24。106 个 cell 都有索引 23；44 个有索引 24；38 个缺少 1–22 中的至少一条 |
| 坐标单位 | `x_um`、`y_um`、`z_um`，列说明写明是 microns。不是像素下标 |
| XY 网格 | 全部互异的 `x_um`、`y_um` 相邻差的最小值和中位数都是 0.1083349609375 µm |
| Z 网格 | 只有 0.3, 0.6, …, 4.2 µm，共 14 个值，步长 0.3 µm |
| 质量字段 | `purity_score`、`match_score`、`hamming_dist`（0–4，中位数 0）、`frag_len`。没有单独的 MAPQ 列 |
| 参考基因组 | 列名是 `hg38_chr`、`hg38_pos` |

`hg38_pos > 0` 时，索引 1–22 的最大坐标落在对应 hg38 常染色体长度之内，索引 23 的最大坐标是 156,004,811（hg38 chrX 为 156,040,895），索引 24 是 56,884,368（hg38 chrY 为 57,227,415），索引 25 的最大坐标是 15,896（hg38 chrM 为 16,569）。文件里没有 “23 = chrX” 这种对照表，所以上面是坐标范围和列名的一致性，不是一张独立的染色体名字表。索引 28、29、30、31 共 6,871 行，`hg38_pos` 全部是 0。索引 26 和 27 只有很少的行，最大坐标约 119 kb 和 111 kb，对不上主染色体长度。

这张表没有 `fov` 或 `fov_cell`。因此不能把 `cell_id` 配到 `fov007/cell003` 这种目录。编号接近不算证据：`cell_id` 3 不是 `cell003`。

注释文件列出了按 FOV 分开的表，例如 `20210127-ftp/annotations/pgp1f/data_tables/fov 7_data_table.csv`，但这些文件不在两个路径里。而且 106 条 processed-cell 记录里，有 102 条的 “Processed Data File” 字段里的 FOV 号和路径里的 FOV 号不一致。例如路径是 `fov001/cell002/`，该字段却写成 `fov 2_data_table.csv`。这个字段不能用来做连接。

注释里的图像路径可以确认体积目录属于哪一批细胞，但不能把锚点行送进这些目录。106 条记录的路径形如：

`/uod/idr/filesets/idr0101-payne-insitugenomeseq/20210421-processed/pgp1/fov007/cell003/`

上一轮 28 个本地目录全部出现在这 106 条路径里，没有多余的本地目录。所以这 28 个目录就是 IDR processed 细胞名的一个子集。远程路径上的文件本身没有下载，本地 TIFF 也没有校验和去对这 106 条记录。锚点表仍然只有全局 `cell_id`。

结论：解码后的 genomic identity 和 µm 坐标已经存在，覆盖 106 个全局 cell id。和现有 28 个 `fovXXX/cellYYY` 体积的对应关系没有建立。状态是 Partial，不是 Missing，也不是已经配上的 Found。

原始 cycle TIFF 里的稀疏荧光仍然只是未解码的测量。这张 CSV 是另一份已经解码的产物，不是从这些 TIFF 现场算出来的。

### 8.3 Recovered Imaging Metadata

来源是 `idr0101-study.txt` 和 `idr0101-experimentA-annotation.csv`。实验写明是 human PGP1 fibroblasts，细胞系字段是 `GM23248`，注释是 `PGP1f (Coriell GM23248)`。这是 imaging 实验的 metadata，不是 Hi-C 文件里的字段。

Study 的 Experiment Size 写的是 `2048x2048x35x4x19`，例子是 `pgp1f_cycle01.nd2 (series 18, z = 12, all channels)`。ND2 没有下载。`idr0101-experimentA-filePaths.tsv` 只指向远程的 `pgp1f_hyb.nd2` 和 `pgp1f.pattern`。

通道在 annotation 里写明，针对的是这套 IGS 实验，不是 TIFF tag：

| 通道 | 注释中的内容 |
|---|---|
| Channel 1 (Cy5) | dibases AT, CG, GC, TA |
| Channel 2 (FITC) | dibases AA, CC, GG, TT |
| Channel 3 (Cy3) | dibases AC, CA, GT, TG |
| Channel 4 (TxRed) | dibases AG, CT, GA, TC |
| Channel 5 | DAPI。hyb ND2 里 Channel 1–4 为空 |
| Channel 6 | Hybridization probe。只出现在 processed cell 的通道描述里 |

这是 SOLiD 颜色空间的二碱基，不是一个通道对应一个碱基。本地文件名是 `ch01`–`ch04`、`stain_dapi`、`stain_hyb`。这个顺序和注释里的 Channel 1–4、DAPI、杂交探针一致，但 TIFF 内部没有荧光团名字，没有导出脚本把 `ch01` 写成 Cy5。

35 个 Z 层对得上 study 里的采集维度，也对得上本地 DAPI 和 hyb 都是 35 层。18 个 cycle 对得上例子里的 “series 18”；study 的第五维写的是 19，本地没有第 19 个 cycle 文件，也没有脚本解释这个差 1。9–16 层的测序体积没有对应的 Z 裁剪表。

`annotations/cell_bounds/fov01_cell_bounds.txt` 到 `fov25_cell_bounds.txt` 共 25 个文件、227 行。study 说明这四列是 cycle 1 核 ROI 的 `x_pos, y_pos, x_len, y_len`，单位是像素，没有 Z。把每个本地细胞的 TIFF 宽高和同一 FOV 的 `x_len, y_len` 比较，包括对调 XY，最近的 L1 距离是 7 到 40 像素，没有一对重合。这些矩形不能解释当前体积的像素尺寸，也不能把 `seg_nucleus.tif` 对回某一层 DAPI。两个路径里都没有生成 mask 的脚本，也没有把 35 层 DAPI 抽样成 9–16 层测序栈的变换。

物理分辨率因此只恢复了一部分：

- 解码坐标的 XY 落在 0.1083349609375 µm 的网格上，Z 落在 0.3 µm 的网格上。这是 CSV 里的数值，不是显微镜 OME/ND2。
- 体积 TIFF 仍然没有可用的 XY pixel size 和 Z-spacing。72 dpi 标签依然不能用。
- 没有配准矩阵。cell bounds 是二维 ROI，而且和现有裁剪的宽高不一致。

### 8.4 Hi-C Provenance Verification

新文件：

`/data/data/VirtualGenome/chromocon/PGP1_Fibroblast/GSE123552/source_hg19/GSE123552_PGP1F_mega_090118.hic`

文件头是 Juicer Tools 1.7.6，前 2 MB 里有基因组字符串 `hg19`，没有 `hg38`、`GM23248`、`PGP1`、`GSM` 或 replicate。头里的统计包括：Hi-C Contacts 1,962,385,628；intra-chromosomal 1,355,811,102；inter-chromosomal 606,574,526。同目录的 bedpe 是 loop 调用，染色体名不带 `chr` 前缀，例如数据行以 `10` 开头。bedpe 不是接触矩阵，也没有细胞系字段。

上一轮 mcool 的日志说，进入 lift 之前的 `.hic observed NONE`、只计 chr1–22、X、Y、在 2.5 Mb 上的接触总和是 1,950,088,693。日志里的输入路径是 staging 目录中的 `hg19_5kb.cool`，没有写 `GSE123552` 或 `PGP1F_mega_090118.hic`。1,962,385,628 和 1,950,088,693 不是同一个统计口径，所以不能用这两个数证明或否定它们是同一份矩阵。本轮没有把 25 GB 的 `.hic` 按同样的染色体和分辨率重新导出。

因此：

- 这份 `.hic` 的文件名带有 GEO 系列号 `GSE123552` 和 `PGP1F_mega`，头里的组装是 hg19。这是本地能确认的来源信息。
- 它是不是 `PGP1_Fibroblast_mega_hg38.mcool` 的直接输入，仍然未验证。
- 文件内部没有 GM23248。公开系列页（OmicsDI 上的 GSE123552 摘要）写的是 “Hi-C maps of 10 library replicates and a mega map”，摘要正文没有印出 GM23248。NCBI GEO 页面本次返回 403，没有用它核对样本表。细胞系不能标成 verified。
- “mega” 出现在文件名里，公开摘要说该系列包含 10 个文库重复和一张 mega map。本地头文件没有列出被合并的文库或 GSM。合并关系和重复清单未在文件内核实。

同一新路径里还有 RPE 的 `GSE71831` 原始 `.hic`（含 `GSE71831_RPE1-WT.hic`）和 HFF 的 `GSE107051`。HFF 的 HiCLift 日志输入是 `GSE107051_Parental_HFF_HiC.10000.cool`，输出名是 `HFF_hTERT_Parental_hg38`，与项目目录里的 4DN 文件 `4DNFIMDOXUT8` 不是同一个处理对象。这些不改变 PGP1 mcool 的结论。

### 8.5 Additional PGP1 Samples

没有发现另一套已经下载的 PGP1 体积。项目目录里的 28 个细胞仍然是唯一的 TIFF。

注释里的 processed 细胞是 106 个，分布在 `fov001` 到 `fov025` 的一部分 FOV 中。28 个本地目录全部属于这 106 个，另外 78 个只有远程路径，没有体积。cell bounds 的 227 个矩形是 cycle 1 的 ROI 清单，比 106 个 processed 细胞更多，不能把 227 当成 227 个已有体积的细胞。原始 FOV ND2、逐细胞 pattern 和逐 FOV 的 data table 都没有出现在两个本地路径里。

所以 28 是 106 个已注释 processed 细胞的子集，不是一个独立实验；多出来的细胞目前只有名字，没有图像。

### 8.6 Remaining Missing Information

| 缺口 | 查过哪里 | 结果 |
|---|---|---|
| `fovXXX/cellYYY` 到 anchor 行的映射 | 合并 CSV 的列；annotation 里的 per-FOV 表名；cell bounds | 合并表没有 FOV。per-FOV CSV 不在本地。不能连接 |
| 体积 TIFF 的 XY pixel size 和 Z-spacing | TIFF 标签、study、annotation、filePaths、全树文件名 | 只有解码坐标的 0.1083349609375 µm 和 0.3 µm 网格。ND2/OME 未下载。TIFF 仍无校准 |
| 18 cycle 对 19，以及 9–16 层对 35 层 | study 的 XYZCT、cell bounds 列、脚本搜索 | 35 层与采集维度一致。没有 Z 裁剪或 cycle 选择脚本 |
| `seg_nucleus.tif` 的来源，以及它和 DAPI 的层对应 | 两个路径的脚本、bounds、注释 | bounds 是二维矩形且宽高对不上。没有 mask 的生成记录 |
| `ch01`–`ch04` 是否严格等于 Cy5、FITC、Cy3、TxRed | annotation 的 Channels 列和 TIFF tag | 实验注释有这个顺序。TIFF 自身没有写荧光团 |
| mcool 是否来自这份 `.hic` | 项目目录的 HiCLift / validation 日志，以及 `.hic` 头 | 日志没有这个文件名。两个接触总数口径不同，未重算 |
| Hi-C 的 GM23248、重复列表、passage | `.hic` 头 2 MB、bedpe、日志 | 文件内没有。不能标成 verified |
| 另外 78 个 processed 细胞的体积 | 两个 chromocon 树 | 只有注释路径，没有文件 |

没有找到解码表，并不等于 cycle TIFF 里没有可恢复的序列信息。那些 TIFF 仍是 18 × 4 通道的原始荧光测量。现在的 CSV 是已经解码的另一份表，而且缺细胞目录键。

### 8.7 Execution Record

2026-10-12，只读检查。没有复制或移动数据，没有改矩阵或图像。

- `stat`、`findmnt`、`readlink -f`：确认两个目录 inode 不同、同在 `/data`、不是 symlink。
- `find` 和 `du`：比较两棵树的前两层、扩展名和体积。新路径约 71 GB。
- 读完 `idr0101-study.txt`、`Data_Description_Fibroblasts.csv`、`idr0101-experimentA-filePaths.tsv`、`idr0101-experimentA-annotation.csv`（156 行）和 `fov07_cell_bounds.txt`。
- 用 csv 全表扫描 `Data_Table_Fibroblasts.csv`（36,602 行）：细胞数、每细胞行数、染色体索引、坐标范围、`z_um` 的唯一值、XY 相邻差。
- 从 annotation 的 `Comment [Image File Path]` 抽出 106 个 `fovNNN/cellMMM`，与项目目录的 28 个细胞目录取交集：28/28 命中，78 个只存在于注释。
- 将 28 个 TIFF 的宽高与对应 FOV 的 `x_len, y_len` 做最近邻，包括 XY 对调。没有重合。
- 读 `.hic` 前 2 MB：magic、`hg19`、Juicer 1.7.6 统计。用 `zcat` 看了 `GSE123552_merged_loops.bedpe.gz` 的表头和第一行。
- 在两个 chromocon 树里搜索 `GSE123552`、`PGP1F_mega`、`090118`。命中只出现在新路径的文件名和 CSV 数值里，没有出现在 mcool 的处理日志中。
- 确认新路径没有 `.py`、`.sh`、`.nd2`、`.ome`、README。
- NCBI GEO 页面返回 403。GSE123552 的系列描述使用了 OmicsDI 上的公开摘要，并在正文里和本地文件证据分开。

## 9. Anchor–voxel pairing

官方仓库是 EBI 上的 IDR FTP，本地注释里的 `20210127-ftp` 和 `20210421-processed` 都在这里：

`https://ftp.ebi.ac.uk/pub/databases/IDR/idr0101-payne-insitugenomeseq/`

本轮没有把图像重新下载进仓库。配对使用的是该 FTP 上的逐 FOV 表，以及和本地 TIFF 的字节核对。

### 9.1 细胞目录怎么对上

逐 FOV 表在：

`20210127-ftp/annotations/pgp1f/data_tables/fov01_data_table.csv` … `fov25_data_table.csv`

这些表有合并表所没有的 `fov` 和 `fov_cell`。25 个文件的行数加起来是 36,602，和 `Data_Table_Fibroblasts.csv` 相同。按 `cell_id` 计数，两边没有一个 cell 对不上。`fov04`、`fov05`、`fov11`、`fov21` 四个文件是空的。

`fov` 是 FOV 编号，`fov_cell` 是该 FOV 里的细胞编号，对应目录 `fov{fov:03d}/cell{fov_cell:03d}`。每个 `(fov, fov_cell)` 只有一个 `cell_id`。上一轮的 28 个本地目录全部能在表里找到，没有目录落空。

官方 processed 图像在：

`20210421-processed/pgp1/fov007/cell003/cell003_t<01-18>_c<01-06>.tif`

`cell003.pattern` 的内容就是这一行命名规则。字节核对：

| 官方文件 | 本地文件 | 证据 |
|---|---|---|
| `fov007/cell003/cell003_t01_c01.tif` | `fov007/cell003/cy01_ch01.tif` | MD5 都是 `2e01b8b091b446b9b472928366840d57`，220,514 字节 |
| `fov007/cell003/cell003_t01_c05.tif` | `fov007/cell003/stain_dapi.tif` | MD5 都是 `758e7e3da4f48f0a08a26aef7e36d56e`，2,292,062 字节 |
| `fov007/cell005/cell005_t01_c01.tif` | `cy01_ch01.tif` | 大小同为 262,646 |
| `fov015/cell011/cell011_t01_c02.tif` | `cy01_ch02.tif` | 大小同为 209,046 |
| `fov018/cell001/cell001_t01_c01.tif` | `cy01_ch01.tif` | 大小同为 213,588 |
| `fov018/cell001/cell001_t01_c05.tif` | `018-all-r00-r2.tif` | 大小同为 2,332,496 |
| `fov018/cell001/cell001_t01_c06.tif` | `018-all-r00-r1.tif` | 大小同为 1,903,784 |
| `fov025/cell005/cell005_t18_c04.tif` | `cy18_ch04.tif` | 大小同为 547,640 |

因此本地文件就是官方 processed TIFF 换了名字，不是另一套裁剪：

- `t01`–`t18` = `cy01`–`cy18`
- `c01`–`c04` = `ch01`–`ch04`
- `c05` = `stain_dapi`；`fov018/cell001` 里没有这个文件名，对应的是 `018-all-r00-r2.tif`
- `c06` = `stain_hyb`；同一细胞里对应 `018-all-r00-r1.tif`

`cell003` 的 `t01`、`t02`、`t10`、`t18` 的 `c05` 大小都是 2,292,062，`c06` 的 `t01` 和 `t18` 都是 1,881,674。DAPI 和杂交通道在每个 timepoint 下各存了一份相同大小的体积；本地只留了一份。测序通道 `c01`–`c04` 才是短 Z 栈。这个 Z 差异在官方 processed 文件里已经存在，不是后来另做的裁剪。

IDR annotation 和 `idr0101-experimentA_processed.yml` 把这 6 个通道写成 Cy5、FITC、Cy3、TxRed、DAPI、Hyb probe。`c05` 与 `stain_dapi.tif` 字节相同，所以第 5 通道就是这份 DAPI。`ch01`–`ch04` 与 `c01`–`c04` 的对应由文件名和大小核对成立。二碱基含义仍来自 annotation，不在 TIFF tag 里：Channel 1 是 AT/CG/GC/TA，Channel 2 是 AA/CC/GG/TT，Channel 3 是 AC/CA/GT/TG，Channel 4 是 AG/CT/GA/TC。

28 个细胞的全局 `cell_id`：

| 目录 | cell_id | anchors | 其中 chr 1–24 且 pos>0 | cycle (Z, Y, X) |
|---|---:|---:|---:|---|
| fov007/cell003 | 29 | 504 | 420 | 12, 163, 211 |
| fov007/cell005 | 31 | 348 | 270 | 12, 173, 203 |
| fov007/cell010 | 36 | 339 | 271 | 12, 169, 191 |
| fov007/cell012 | 38 | 239 | 197 | 12, 219, 190 |
| fov007/cell013 | 39 | 258 | 213 | 15, 210, 174 |
| fov007/cell014 | 40 | 377 | 303 | 15, 181, 205 |
| fov015/cell011 | 66 | 443 | 349 | 13, 212, 160 |
| fov016/cell001 | 67 | 366 | 288 | 14, 189, 157 |
| fov016/cell002 | 68 | 483 | 399 | 16, 154, 239 |
| fov016/cell005 | 70 | 503 | 403 | 13, 198, 229 |
| fov016/cell008 | 73 | 304 | 247 | 15, 184, 189 |
| fov018/cell001 | 85 | 728 | 601 | 13, 185, 208 |
| fov018/cell007 | 88 | 372 | 285 | 15, 193, 183 |
| fov018/cell009 | 89 | 286 | 233 | 12, 179, 199 |
| fov019/cell003 | 91 | 617 | 491 | 13, 210, 209 |
| fov019/cell005 | 93 | 341 | 285 | 13, 223, 144 |
| fov019/cell006 | 94 | 571 | 475 | 15, 209, 200 |
| fov019/cell007 | 95 | 317 | 252 | 13, 210, 196 |
| fov019/cell008 | 96 | 438 | 343 | 15, 207, 187 |
| fov020/cell006 | 97 | 240 | 192 | 13, 199, 217 |
| fov022/cell001 | 98 | 240 | 199 | 9, 214, 183 |
| fov022/cell003 | 99 | 233 | 184 | 12, 198, 174 |
| fov022/cell004 | 100 | 286 | 229 | 16, 249, 221 |
| fov024/cell001 | 102 | 344 | 281 | 11, 191, 175 |
| fov024/cell002 | 103 | 359 | 291 | 11, 168, 218 |
| fov024/cell004 | 104 | 486 | 403 | 11, 232, 179 |
| fov025/cell001 | 105 | 238 | 189 | 13, 195, 153 |
| fov025/cell005 | 106 | 211 | 171 | 11, 218, 254 |

28 个细胞共 10,471 个 anchors，其中 8,464 个落在染色体索引 1–24 且 `hg38_pos > 0`。其余 78 个有表无体积的细胞没有本地 TIFF。

### 9.2 坐标落在哪个体素

`x_um / 0.1083349609375`、`y_um / 0.1083349609375` 和 `z_um / 0.3` 都是整数，残差在 1e-14 量级。所以表里的微米值就是体素下标乘固定步长，不是独立测量的物理坐标。

用同一套规则检查全部 10,471 个点：

- `voxel_z = round(z_um / 0.3)`，对应 cycle TIFF 的页，0-based
- `voxel_y = round(x_um / 0.1083349609375)`，对应 `ImageLength`
- `voxel_x = round(y_um / 0.1083349609375)`，对应 `ImageWidth`

10,471 / 10,471 落在该细胞的 cycle 体积内。把 `x_um` 当成 ImageWidth、`y_um` 当成 ImageLength 时，只有 9,634 / 10,471（92.0%）落在体积内。因此列名里的 x 对的是 TIFF 的行（Y），y 对的是列（X）。文件里没有一句文字说明这个轴顺序；这是全表只用这一条规则就能完全落入体积的结果。

Z 下标的范围在每个细胞里都落在该 cycle 栈内，例如 `fov007/cell003` 是 3–10，而体积 Z 是 12。DAPI 仍是 35 层、XY 与 cycle 相同。anchor 的 Z 下标也小于 35，但这只说明用同一下标去读 DAPI 不会越界，不能证明 DAPI 的第 i 层就是 cycle 的第 i 层。`seg_nucleus.tif` 不在官方 `c01`–`c06` 里。把落在 cycle 体积内的点拿去查这张 mask，8,475 / 10,471（80.9%）落在前景。比例按细胞从 0.583 到 0.958。坐标和体积是对齐的；mask 并没有包住每一个 anchor。

### 9.3 仍然没有的东西

- 原始 ND2 和显微镜 OME 仍不在本地。0.1083349609375 µm 和 0.3 µm 是解码表的换算步长，不是从采集文件读出的标定。
- 没有配准矩阵。官方 processed TIFF 已经是细胞裁剪，锚点直接使用这个裁剪的体素下标。
- `seg_nucleus.tif` 仍没有生成脚本。
- Hi-C 的 `.hic` 与 mcool 是否为同一份矩阵，这一轮没有重算。

## 10. PGP1 Spatial Coordinate Validation

本轮只核对坐标、mask 和已有的 homolog 标签。没有改 TIFF、CSV 或 Hi-C，没有做 reconstruction，也没有训练模型。

官方坐标写在 [csv_to_points.py](https://github.com/IDR/idr0101-payne-insitugenomeseq/blob/master/scripts/csv_to_points.py)。对 experiment A 的 processed 图像，脚本把每个 anchor 画成一个点：

```text
point.y = x_um * 9.2306
point.x = y_um * 9.2306
point.theZ = ROUND_HALF_UP(float(z_um) * 2.5)
```

注释写明 X/Y 要对调。`scripts/README.md` 把像素尺寸设成 XY 0.108335 µm、Z 0.4 µm。`2.5 = 1/0.4`，`9.2306` 约等于 `1/0.108335`。

因此有两套 Z：

| 映射 | 定义 | 来源 |
|---|---|---|
| A | `round(z_um / 0.3)` | 上一轮根据 `z_um` 的 0.3 µm 网格得到的下标 |
| B | `Decimal(float(z_um) * 2.5)` 后 `ROUND_HALF_UP` | 官方脚本，对应图像 Z 标定 0.4 µm |

`z_um` 本身只取 0.3, 0.6, …, 4.2。这是定位坐标的量化网格。0.4 µm 是 IDR 给 processed 图像设定的层间距，不是这张表里的采样间隔。两者不是同一个数。

对全部 10,471 个坐标，`x_um / 0.1083349609375` 与 `x_um * 9.2306` 四舍五入后的体素下标完全相同（Y 方向 0 个不同，X 方向 0 个不同，最大差 0.00081 像素）。下面的比较只改 Z，XY 用官方对调后的下标：

- `voxel_y = round(x_um * 9.2306)`，沿 `ImageLength`
- `voxel_x = round(y_um * 9.2306)`，沿 `ImageWidth`

### 10.1 两种 Z 映射

两种映射都让 10,471 / 10,471 个点落在 cycle 体积内，所以不能靠是否越界来取舍。mask 重叠和荧光强度把它们分开。

| z_um | A | B |
|---:|---:|---:|
| 0.3 | 1 | 1 |
| 0.6 | 2 | 2 |
| 0.9 | 3 | 2 |
| 1.2 | 4 | 3 |
| 1.5 | 5 | 4 |
| 1.8 | 6 | 5 |
| 2.1 | 7 | 5 |
| 2.4 | 8 | 6 |
| 2.7 | 9 | 7 |
| 3.0 | 10 | 8 |
| 3.3 | 11 | 8 |
| 3.6 | 12 | 9 |
| 3.9 | 13 | 10 |
| 4.2 | 14 | 11 |

全局 mask 前景比例：

| 集合 | n | A 在体积内 | A 在 mask 内 | B 在体积内 | B 在 mask 内 |
|---|---:|---:|---:|---:|---:|
| 全部 anchors | 10,471 | 1.000 | 0.809 | 1.000 | 0.909 |
| 主染色体且 pos>0 | 8,464 | 1.000 | 0.812 | 1.000 | 0.906 |

22 个细胞是 B 更高，6 个是 A 更高。A 更高的是 fov019 的 cell003、cell005、cell006、cell007、cell008，以及 fov025/cell001。

| 目录 | n | A 全部 / 有效 | B 全部 / 有效 |
|---|---:|---|---|
| fov007/cell003 | 504 | 0.867 / 0.862 | 0.954 / 0.948 |
| fov007/cell005 | 348 | 0.874 / 0.863 | 0.902 / 0.900 |
| fov007/cell010 | 339 | 0.814 / 0.830 | 0.912 / 0.926 |
| fov007/cell012 | 239 | 0.921 / 0.924 | 0.950 / 0.959 |
| fov007/cell013 | 258 | 0.841 / 0.850 | 0.899 / 0.897 |
| fov007/cell014 | 377 | 0.923 / 0.917 | 0.928 / 0.927 |
| fov015/cell011 | 443 | 0.734 / 0.756 | 0.919 / 0.908 |
| fov016/cell001 | 366 | 0.784 / 0.757 | 0.948 / 0.944 |
| fov016/cell002 | 483 | 0.584 / 0.584 | 0.911 / 0.897 |
| fov016/cell005 | 503 | 0.791 / 0.801 | 0.926 / 0.928 |
| fov016/cell008 | 304 | 0.826 / 0.822 | 0.928 / 0.915 |
| fov018/cell001 | 728 | 0.801 / 0.802 | 0.949 / 0.947 |
| fov018/cell007 | 372 | 0.645 / 0.677 | 0.930 / 0.923 |
| fov018/cell009 | 286 | 0.913 / 0.906 | 0.934 / 0.927 |
| fov019/cell003 | 617 | 0.958 / 0.959 | 0.938 / 0.937 |
| fov019/cell005 | 341 | 0.906 / 0.898 | 0.845 / 0.828 |
| fov019/cell006 | 571 | 0.925 / 0.918 | 0.877 / 0.869 |
| fov019/cell007 | 317 | 0.874 / 0.877 | 0.776 / 0.758 |
| fov019/cell008 | 438 | 0.886 / 0.898 | 0.813 / 0.822 |
| fov020/cell006 | 240 | 0.654 / 0.661 | 0.863 / 0.870 |
| fov022/cell001 | 240 | 0.583 / 0.583 | 0.846 / 0.854 |
| fov022/cell003 | 233 | 0.867 / 0.870 | 0.931 / 0.935 |
| fov022/cell004 | 286 | 0.668 / 0.686 | 0.913 / 0.921 |
| fov024/cell001 | 344 | 0.797 / 0.786 | 0.916 / 0.911 |
| fov024/cell002 | 359 | 0.735 / 0.753 | 0.944 / 0.942 |
| fov024/cell004 | 486 | 0.660 / 0.663 | 0.920 / 0.921 |
| fov025/cell001 | 238 | 0.903 / 0.899 | 0.899 / 0.894 |
| fov025/cell005 | 211 | 0.896 / 0.889 | 0.900 / 0.889 |

有 anchor 的 Z 层上，按 anchor 数加权的前景比例是 A 0.809、B 0.909。

### 10.2 Mask 外面的点

上一轮约 19.1% 落在 mask 外，用的是映射 A：1,996 / 10,471。映射 B 是 949 / 10,471（9.06%）。有效主染色体 anchors 分别是 1,595 / 8,464 和 792 / 8,464。这些点都还在体积里面，没有飞出图像。

到最近前景体素的物理距离（XY 用 0.108335 µm；A 的 Z 用 0.3 µm，B 的 Z 用 0.4 µm）：

| 集合 | 映射 | n 在 mask 外 | 中位距离 | ≤1 µm | ≤2 µm | >5 µm | 最大 |
|---|---|---:|---:|---:|---:|---:|---:|
| 全部 | A | 1,996 | 0.30 µm | 0.983 | 0.999 | 0 | 2.27 µm |
| 有效主染色体 | A | 1,595 | 0.30 µm | 0.983 | 0.999 | 0 | 2.27 µm |
| 全部 | B | 949 | 0.31 µm | 0.961 | 0.999 | 0 | 2.19 µm |
| 有效主染色体 | B | 792 | 0.31 µm | 0.961 | 0.999 | 0 | 2.19 µm |

没有远离核的一群点。1 µm 大约是 9 个 XY 像素，中位距离大约是 3 个 XY 像素，贴在 mask 边界上。

质量：`hamming_dist` 的中位数在 mask 内和 mask 外都是 0。映射 A 下，mask 外的 `purity_score` / `match_score` 中位数（1.17 / 1.28）并不低于 mask 内（1.08 / 1.20）。映射 B 下，mask 外略低（0.96 / 0.98，对内 1.11 / 1.24），但不是另一类失败比对。

荧光：信号定义为 18 个 cycle、4 个测序通道在该体素的最大值，不含 DAPI。映射 A 上，mask 内中位数 262，mask 外 171。映射 B 上，mask 内 298，mask 外 319。映射 B 的 mask 外点仍然亮，和核内点同一量级。所以这些点是落在二值 mask 外面的定位点，不是背景噪声。本轮没有删点，也没有改 segmentation。

### 10.3 和测序荧光的位置关系

三个检查细胞是 fov018/cell001（728 个 anchors）、fov007/cell003（504）、fov025/cell005（211，28 个细胞里最少）。图在：

- `reports/spatial_validation/fov018_cell001.png`
- `reports/spatial_validation/fov007_cell003.png`
- `reports/spatial_validation/fov025_cell005.png`

灰度为测序通道在 cycle 和 Z 上的最大值投影，蓝线是 mask 的投影轮廓，绿点在 mask 内，红点在 mask 外。XZ/YZ 很扁，因为 Z 只有 9–16 层，而 XY 大约 200 像素。

全部 28 个细胞都做了对照。每个 anchor 在同一 Z 层上抽一个均匀随机的 XY。零位移时，anchor 中心亮度相对随机点的倍数是 10.8–34.3（A）和 12.1–25.5（B）。anchor 亮过与它配对的随机点的比例是 0.822–0.934（A）和 0.812–0.925（B）。坐标落在测序亮斑上，不是落在空白像素上。这个共定位只说明 TIFF 和下标一致；anchor 本来就是从这些图像定位出来的，不能单独证明基因组比对正确。

零位移不是亮度峰值。在 `dz, dy, dx` 各搜 `[-3,3]`、`[-4,4]`、`[-4,4]` 时，28/28 个细胞的峰值都不在 `(0,0,0)`：

- 映射 A：28/28 的峰值在 `dz=-1`，其中 27 个同时是 `dy=-1, dx=-1`。
- 映射 B：XY 同样是 `dy=-1, dx=-1`（27/28）；`dz` 是 0（12 个细胞）或 +1（16 个细胞）。

例如 fov007/cell003，A 的零位移中位数是 216，移到 `(-1,-1,-1)` 后是 502；B 的零位移是 265，移到 `(1,-1,-1)` 后是 500。未移动时 B 已经比 A 更亮。移动之后两者接近，说明多出来的亮度主要来自固定的 1 像素 XY 偏移，Z 上 A 和 B 分别偏在峰值的两侧。官方点坐标是浮点，没有再做这 1 像素平移。这个偏移是观察结果，不是要写回原始表的校正。

### 10.4 DAPI 和 sequencing volume

官方 processed 图像是 `t01`–`t18` × `c01`–`c06`。`c01`–`c04` 是测序通道，Z 为 9–16。`c05` 是 DAPI，`c06` 是杂交探针，Z 为 35，XY 与测序体积相同。

`fov007/cell003` 的官方 `t01_c05`、`t02_c05` 和本地 `stain_dapi.tif` 的 MD5 都是 `758e7e3da4f48f0a08a26aef7e36d56e`。DAPI 不是 18 次不同的采集，而是同一份 35 层体积被挂到每个 timepoint 上。

IDR 把整个 Project 的 Z 像素尺寸设成 0.4 µm。这没有说明 35 层 DAPI 的第 i 层等于 12 层测序体积的第 i 层。三个细胞上，用各层平均亮度做诊断性滑动相关：零偏移的相关系数是 0.20、0.01 和 -0.16；最高相关出现在把测序栈放到 DAPI 的第 3、4、5 层，相关系数约 0.967，而且三个细胞的偏移并不相同。没有 metadata 给出统一的 Z 原点。DAPI 与 sequencing volume 的层对应仍然是 unresolved。

### 10.5 Diploid anchors

有效 anchors 用 `hg38_chr` 1–24 且 `hg38_pos > 0`，共 8,464。索引 1–22 的坐标范围与 hg38 常染色体一致，23、24 的最大坐标分别落在 chrX、chrY 的长度内。官方脚本把它们标成 `hg38_chrN`，没有另给一张 `23=chrX` 的表。

28 个细胞里，chr 1–14、17、18、20、23 都有至少一个有效 anchor。chr15、16、19 各缺 1 个细胞，chr21 缺 3 个，chr22 缺 6 个。chr24 只在 14 个细胞里出现，每个细胞 1–2 个点。每条常染色体的每细胞中位数大约是 chr1 的 20 个到 chr22 的 2 个。

表里已经有两套 territory 标签，来自 `idr0101-study.txt` 的列说明，不是本轮新算的：

- `cluster`：k-medoids 加人工检查，0 表示未归类，1/2 表示两类
- `mle_cluster`：最大似然，同样是 0、1、2

在 8,464 个有效 anchors 里，`mle_cluster` 为 0 的有 3,917（46.3%），为 1 的有 2,528，为 2 的有 2,019。常染色体上，`cluster` 与 `mle_cluster` 一致的有 5,454 / 8,139（67.0%）。188 个「细胞 × 常染色体」同时有至少 5 个 mle 标签 1 和 5 个标签 2。用映射 B 的微米坐标算这两组的质心距离，中位数 9.78 µm，最小 1.25 µm，188 个里 187 个大于 2 µm。已有标签在空间上是分开的两类，但将近一半的有效 anchor 没有 homolog 标签。本轮没有把同一基因组 bin 的点平均，也没有把一条染色体上的全部点当成一个 homolog。

### 10.6 已经核实和仍未解决的关系

已经核实：

- XY：官方对调后的体素下标。`9.2306` 和 `1/0.1083349609375` 落到同一个整数。
- Z：官方映射 B 是 IDR 画到 processed 图像上的层号，对应 0.4 µm/层。未平移时，它的 mask 重叠和测序亮度都高于映射 A。
- 0.3 µm 是 `z_um` 的定位网格；0.4 µm 是图像标定。映射 A 把定位网格直接当成了层号。
- mask 外的点贴着核边界，映射 B 下约占 9%，距离中位数 0.31 µm，仍有测序荧光。
- `mle_cluster` / `cluster` 已包含部分 homolog 标记，两类质心通常相距约 10 µm。

仍未解决：

- 亮度峰值相对整数下标有稳定的约 1 像素 XY 偏移；映射 B 的 Z 还差 0 或 +1 层。官方点是浮点，没有这份整数平移。
- DAPI 35 层与测序 9–16 层没有可引用的层对应。诊断性相关给出的偏移随细胞变化。
- 46% 的有效 anchors 没有 homolog 标签。两条标签也不完全一致。
- 荧光共定位不能独立证明 `hg38_pos` 的比对是对的。

### 10.7 执行记录

- 读了 `scripts/csv_to_points.py` 和 `scripts/README.md`。
- 坐标来自 `/tmp/idr0101_tables/fov##_data_table.csv`，即上一轮从 IDR FTP 下载的官方表，没有改这些文件。
- 脚本是 `analysis/pgp1_spatial_validation.py`。它对 28 个细胞读了 cycle TIFF 和 `seg_nucleus.tif`，用两种 Z 计算体积内比例、mask 重叠、到前景的距离、质量和荧光。随机对照种子是 20261012。
- 结果数字在 `reports/spatial_validation/summary.json`，三张检查图在同目录。
- `fov007/cell003` 的官方 `t01_c05` 与 `t02_c05` 用 MD5 对照了本地 `stain_dapi.tif`。
- 没有 commit，没有 push。
