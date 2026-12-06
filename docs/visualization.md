# PGP1 三维 voxel 可视化

Viewer 只保留 Sphere Voxel Visualization。每个被选中的显微 voxel 画成一个球体。球体只标出 voxel 的位置，不是 chromatin particle。没有 volume rendering，没有 cuboid，没有 reconstruction，也没有 optimization / diffusion。

DAPI 和 decoded genomic anchors 是两个独立的 glyph 图层。物理 spacing 用原论文采集值：X、Y 0.108335 μm，Z 0.3 μm。TIFF 本身没有 Z spacing。IDR 后写的 0.4 μm 只留在 `visualization/voxel_grid.py`，球体和 anchor 都不使用它。原始 TIFF metadata 不改。

## 1. 删除的 Volume Rendering 和 Cuboid

从 `visualization/pgp1_viewer.py` 去掉了：

- 显示模式切换，以及 Volume rendering 的界面。
- `render_volume`、`_add_intensity_volume`、GPU ray-cast mapper、scalar opacity / color transfer function、gamma、体渲染用的强度窗口。
- 正交切片、nucleus boundary、体渲染裁剪平面。
- `vtkCubeSource`、立方体边长、XY voxel gap。

Opacity、Intensity colormap、Clipping、Z 层窗口、单层、旋转缩放平移、28 个细胞、DAPI / Sequencing、cycle / channel 都还在。Clipping 现在是丢掉轴一侧的球体，不是对体数据加切面。

## 2. Sphere Glyph

实现在 `visualization/discrete_voxels.py`。一个 `vtkSphereSource`（经度 24、纬度 16）接到一个 `vtkOpenGLGlyph3DMapper`。选中的 voxel 共用这一个球体，没有为每个球建 actor。`ScalingOff`，半径不随强度变化。

球心是原来的 voxel 中心。Z-layer gap \(g\) 只加在显示坐标上：

\[
(x+0.5)\times 0.108335,\quad (y+0.5)\times 0.108335,\quad (k+0.5)\times 0.3 + k g
\]

\(g=0\) 时 Z 回到 \((k+0.5)\times 0.3\)。`reports/voxel_visualization/spheres/` 里较早的图是在 Viewer 仍使用 IDR 0.4 μm 显示间距时截的，层间距表也对应那一次；当前球体使用 0.3 μm。

半径各向同性，不按 Z spacing 拉长。默认 0.045 μm（直径 0.09 μm），小于 XY 间距 0.108335 μm，所以默认不会粘成片。滑块和数值框的范围是 0.005–0.2 μm，步进 0.001。改半径不重新选 voxel，也不改球心。

DAPI 球体始终按原始 TIFF intensity 着色，色标标题是 Raw intensity。没有 Uniform 颜色模式，也没有 Voxel color mode 下拉框。Z isolation 只决定哪些球被画出来，不改用于着色的强度。Genomic anchors 按染色体着色，不受 DAPI colormap 影响。

![fov007 close spheres](../reports/voxel_visualization/spheres/fov007_cell003_dapi_spheres_close.png)

## 3. 水平碎片

上一版 DAPI 的水平条不是 Z-local filtering 造成的。默认 isolation 是 Raw。

原因是几何加选择：

- 全局最亮 8% 在 fov007/cell003 选出 96314 个 voxel，cutoff 5180。其中一层最多 18195 个，至少 7 层每层超过 500 个。
- 这些 voxel 画成 \(0.108335\times 0.108335\times 0.4\) μm 的立方体，XY gap 为 0，同一层在 XY 上拼成一整片，厚度 0.4 μm。XZ 视角里每一层就是一条横条。

现在默认是全局最亮 1%，球体半径 0.045 μm。fov007 这一档是 12040 个，cutoff 8150。球与球之间有约 0.018 μm 的空隙，不再拼成板。XZ 里仍能看到若干层，因为亮的 DAPI 本来就集中在少数 Z 层；放大后是分开的球。

![fov007 iso 1%](../reports/voxel_visualization/spheres/fov007_cell003_dapi_global_1_iso.png)

## 4. Brightest percent

滑块和数值框绑在同一个状态上，范围 0.01–100%，步进 0.01。输入 0.1、0.5、1、1.5、2 都会按 0.01 四舍五入后重算。快捷按钮是 0.1%、0.5%、1%、2%、5%、10%。信息栏给出选中数、cutoff，以及实际画出来的强度范围。

两种范围：

| 范围 | 分母 | 额外条件 |
| --- | --- | --- |
| Global | 当前 Z 窗口里的全部 voxel，包括 0 | Raw 模式下不再套一层隐藏阈值 |
| Per layer | 每一层自己的全部 voxel，包括 0 | 必须再过该体积的原始强度下限，避免暗层把自己的噪声选进来 |

Per-layer 的下限在每次换细胞或切换 DAPI/Sequencing 时设成该体积的第 90 百分位，界面里可以改。Cutoff 上的并列都保留，所以实际比例可以略高于请求。超过 450000 时按分数保留，再用更小的 z、y、x 索引断开并列，不随机丢弃。

Z isolation 仍是可选项，默认 Raw。DAPI 不会默认打开 Z local peak。Z-local contrast 只决定哪些球被画，颜色仍用原始强度。它不是 PSF deconvolution。

## 5. Z-layer gap

默认 0.2 μm。只增加相邻层的显示间距，不改半径、XY 坐标或物理 spacing。当前层中心距是 \(0.3+g\)。\(g=0\) 时中心距回到 0.3 μm。DAPI 球体和 genomic anchors 使用同一个 gap。下面这张表和配图来自当时 Z=0.4 μm 的显示间距，数值是 \(0.4+g\)。

fov007/cell003、全局最亮 1%、12040 个球，半径始终 0.045 μm，XY 中心位移为 0：

| gap | 测得层中心距 |
| --- | --- |
| 0 μm | 0.40 μm |
| 0.2 μm | 0.60 μm |
| 0.4 μm | 0.80 μm |
| 0.8 μm | 1.20 μm |

![fov007 gaps](../reports/voxel_visualization/spheres/fov007_cell003_dapi_gaps.png)

## 6. 三个细胞

DAPI，半径 0.045 μm，Z-layer gap 0.2 μm，Uniform，opacity 1，isolation Raw。Per-layer 使用该细胞体积的第 90 百分位作为原始强度下限。

| Cell | Global 0.5% | Global 1% | Global 2% | Per-layer 0.5% | Per-layer 1% | Per-layer 2% | Per-layer 下限 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fov007/cell003 | 6028，cutoff 8538 | 12040，cutoff 8150 | 24083，cutoff 7645 | 1416，9 层 | 2792，9 层 | 5545，9 层 | 4295 |
| fov018/cell001 | 6748，cutoff 5200 | 13493，cutoff 4877 | 26936，cutoff 4480 | 1731，9 层 | 3473，9 层 | 6841，9 层 | 2760 |
| fov025/cell005 | 9696，cutoff 13438 | 19392，cutoff 12544 | 38770，cutoff 11417 | 2505，10 层 | 5001，10 层 | 9978，10 层 | 5427 |

Global cutoff 是该百分比在全部体素（含 0）上的分界，并列保留。

Sequencing cy01/ch01、全局最亮 1%：fov007 是 4134 个，cutoff 363；fov018 是 5012 个，cutoff 304；fov025 是 6098 个，cutoff 205。

![fov007 percents](../reports/voxel_visualization/spheres/fov007_cell003_dapi_percents.png)

![fov018 percents](../reports/voxel_visualization/spheres/fov018_cell001_dapi_percents.png)

![fov025 percents](../reports/voxel_visualization/spheres/fov025_cell005_dapi_percents.png)

![fov018 iso](../reports/voxel_visualization/spheres/fov018_cell001_dapi_global_1_iso.png)

![fov025 iso](../reports/voxel_visualization/spheres/fov025_cell005_dapi_global_1_iso.png)

![fov007 sequencing](../reports/voxel_visualization/spheres/fov007_cell003_seq_global_1p0.png)

颜色对比是同一批全局 1% 的球：

![fov007 color](../reports/voxel_visualization/spheres/fov007_cell003_dapi_color.png)

## 7. 交互和性能

`visualization/check_viewer.py` 在三个细胞上检查了：球体 mapper、半径 0.045 μm、gap 0.2 μm 的层间距 0.5 μm、gap 0 回到 0.3 μm 且半径不变、XY 不移动、0.5% 少于 1%、裁剪减少球体、DAPI 使用 intensity colormap 和 colorbar、切换 Sequencing 后 Z 更短且 isolation 仍是 Raw。同一脚本还检查 anchor 索引、gap 同步、held-out 默认隐藏，以及 `fov007/cell014` 不显示 overlay。

渲染计时是 NVIDIA H100、EGL，一个 `vtkOpenGLGlyph3DMapper`。fov007 DAPI：

| 操作 | 球体数 | 时间 |
| --- | --- | --- |
| Global 0.5% | 6028 | 0.09 s |
| Global 1% | 12040 | 0.05 s |
| Global 2% | 24083 | 0.08 s |
| Global 5% | 60208 | 0.15 s |
| Global 10% | 120391 | 0.29 s |
| 只改 gap、半径或颜色（10% 那一组） | 120391 | 0.13–0.14 s |
| fov025 Global 1% | 19392 | 0.11 s |

只改 gap 或半径不重读 TIFF，也不重算选择。换细胞会清掉 geometry 和 Z-contrast 缓存。

本机没有物理显示器。页面验收用的是 headless Chromium 的真实鼠标事件，不是只调用 Python 选中函数。1440×900 时画布从侧栏右侧铺到窗口右下角，底部和右侧余量为 0。760×900 并收起侧栏后，画布宽 760 px，顶栏以下没有空白。用 SSH 转发后可以在本地浏览器里打开：

```bash
ssh -L 8080:127.0.0.1:8080 <user>@<server>
```

```bash
/data/Joe/conda_envs/hic_env/bin/python visualization/pgp1_viewer.py --host 127.0.0.1 --port 8080
/data/Joe/conda_envs/hic_env/bin/python visualization/check_viewer.py
/data/Joe/conda_envs/hic_env/bin/python visualization/sphere_report.py
```

## 8. DAPI 与 genomic anchors

坐标和注册表在 `prepared/pgp1/coordinate_registration.json`。只有 `registration_status=verified` 的细胞画出 anchors。公式是：

```text
row = round(x_um * 2048 / 221.87) - 1
col = round(y_um * 2048 / 221.87) - 1
z_dapi = round(z_um / 0.3) - 1 + offset_cell
```

`row` 是图像 Y，`col` 是图像 X。球心与 DAPI 相同，gap 也相同。Benchmark 细胞默认只画 train anchors。Held-out 有单独开关，打开后在点选文字里标成 held-out，不写回 split，也不参与配准。ambiguous 细胞不借用别的细胞的 offset。

染色体颜色在侧栏图例里，图例默认折叠，展开后是两列。点选一个 anchor 会显示染色体、hg38 位置、原始微米坐标、DAPI 索引，以及表里已有的 `cluster` / `mle_cluster` 和质量字段。这两个 cluster 字段按原表显示，不重新指定 homolog。Held-out anchor 的卡片以 `HELD-OUT` 开头。

点选走浏览器的 click 事件。Trame 默认的 `@click="trigger(...)"` 不把事件对象传给 Python，所以面板收不到坐标。现在绑定是 `trigger(handler, [$event])`。PyVista 会把 `LeftButtonReleaseEvent` 交给 interactor style，而 style 没有 `GetEventPosition`；拖动判断改从 style 的 interactor 读坐标，移动超过 6 px 就不算点击。选中用同一条射线比较 anchor 球和 DAPI 球，靠相机更近的 DAPI 球不会误选后面的 anchor。换细胞、换染色体筛选后，若原来的 anchor 不在当前列表里，选中状态清空。

页面是 `VAppLayout` 里的 flex：顶栏 56 px，侧栏 340 px 独立滚动，三维视图 `position:absolute; inset:0` 占满剩余区域。顶栏菜单按钮可以收起侧栏。注册状态是一行文字。Selected anchor 卡片放在 anchor 控件下面。下拉选项放在 state 数组里，避免 Trame 把二元组当成字符串、再被 Vuetify 拆成单字符。

截图在 `reports/pgp1_coordinate_registration/overlay/`。截图时把 anchor 半径放到 0.16 μm、DAPI opacity 放到 0.55，便于同时看见两层；界面默认仍是 DAPI 半径 0.045 μm、anchor 半径 0.08 μm、两侧 opacity 1。

![fov007 overlay](../reports/pgp1_coordinate_registration/overlay/fov007_cell003_dapi_anchors_iso.png)

![fov007 overlay xz](../reports/pgp1_coordinate_registration/overlay/fov007_cell003_dapi_anchors_xz.png)

![fov018 overlay](../reports/pgp1_coordinate_registration/overlay/fov018_cell001_dapi_anchors_iso.png)

![fov025 overlay xz](../reports/pgp1_coordinate_registration/overlay/fov025_cell005_dapi_anchors_xz.png)

![ambiguous cell](../reports/pgp1_coordinate_registration/overlay/fov007_cell014_overlay_blocked.png)

本轮页面截图：

![1440×900](../reports/pgp1_coordinate_registration/overlay/ui_1440x900.png)

![colormap menu](../reports/pgp1_coordinate_registration/overlay/ui_colormap_menu.png)

![cell menu](../reports/pgp1_coordinate_registration/overlay/ui_cell_menu.png)

![760 canvas](../reports/pgp1_coordinate_registration/overlay/ui_760_canvas.png)

![held-out pick](../reports/pgp1_coordinate_registration/overlay/ui_heldout_pick.png)

## 9. 修改的文件

- `visualization/pgp1_viewer.py`：球体界面，加上 DAPI / anchor 两个图层。
- `visualization/pgp1_calibration.py`：论文 XY 0.108335 μm、Z 0.3 μm，以及 anchor 索引公式。
- `visualization/anchor_overlay.py`：染色体着色的 anchor glyph。
- `visualization/discrete_voxels.py`：球体中心改用 0.3 μm。IDR 的 0.4 μm 留在 `voxel_grid.py`。
- `visualization/check_viewer.py`：球体和 overlay 检查。
- `visualization/overlay_report.py`：28 个细胞的加载检查和截图。
- `visualization/sphere_report.py`：较早的球体截图。只读 TIFF。
- `docs/visualization.md`：本文。
- `reports/pgp1_coordinate_registration/overlay/`：DAPI + anchor 截图。
- `reports/voxel_visualization/spheres/`：较早的球体图，当时 Z 显示间距是 0.4 μm。

`reports/voxel_visualization/discrete/` 和较早的 `z_gap/` 是 cuboid 时期的图。`visualization/z_layer_report.py` 已停用，避免再按旧接口画立方体。

没有修改 TIFF、CSV、Parquet、Hi-C、genomic anchor 或 benchmark split。没有 reconstruction，没有 optimization diffusion，没有 commit，也没有 push。
