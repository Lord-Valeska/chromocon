# D2B 平滑支撑前向与离散伴随

伴随精确对应这一套求积和 C2 taper 离散，不是连续积分的解析伴随。D2A 源码和试点数组没有改。

细胞 `fov016/cell002`，46 条曲线，2 个核。冻结面板 `174946`，节点 `{'GL4': 699784, 'GL8': 1399568, 'GL8x2': 2799136}`。

图像比较：

- strict smoothGL8_vs_D2A: raw L1 `2.569275101256733e-11`，raw peak `2.3985232640425958e-11`，processed L1 `2.2927368993012943e-11`，processed peak `1.882041458513463e-11`
- revised smoothGL8_vs_D2A: raw L1 `2.5459190633278736e-11`，raw peak `2.4305554588582265e-11`，processed L1 `2.2289889793618465e-11`，processed peak `2.031819769413746e-11`
- strict GL4_vs_GL8_base: raw L1 `5.870931159497415e-13`，raw peak `2.8744023340514468e-11`，processed L1 `4.977446785537526e-13`，processed peak `1.8741301268751782e-11`
- strict GL8x2_vs_GL8_base: raw L1 `2.844469086966083e-14`，raw peak `7.626607058114387e-14`，processed L1 `2.8225813343755268e-14`，processed peak `5.756675916918263e-14`
- revised GL4_vs_GL8_base: raw L1 `1.0022824027087328e-12`，raw peak `5.6443231423718356e-11`，processed L1 `8.143803169665439e-13`，processed peak `3.178058029355531e-11`
- revised GL8x2_vs_GL8_base: raw L1 `2.2802351752714946e-14`，raw peak `7.156307058798875e-14`，processed L1 `2.2507170660296408e-14`，processed peak `5.808358540144289e-14`
- strict GL4_vs_GL8_A+1e-3: raw L1 `5.837936605785093e-13`，raw peak `2.7227569696032052e-11`，processed L1 `4.948448282341243e-13`，processed peak `1.7686187482696912e-11`
- strict GL8x2_vs_GL8_A+1e-3: raw L1 `2.8448542380665655e-14`，raw peak `7.916966159864699e-14`，processed L1 `2.8223938446891432e-14`，processed peak `6.956064773424375e-14`

严格核 GL8、方向 A、探针 A 的计时（秒）：`{'jvp': 9.405525697860867, 'resample': 0.12662181816995144, 'stencil_vjp': 10.743626626208425, 'basis_chain': 0.03438941715285182, 'complete_vjp': 10.904637861531228}`。
总墙钟 `804.5` 秒，最大 RSS `1124732` KiB。
无效位点探针的 VJP 精确为 0。chr5_c1 的 `U.T` 方向内积通过 1e-10。每个指定情形的 4 个步长都记在 `gradient_checks.csv`。探针 A 在 h=0.001 的标量差分误差约为 2e-5，另外三个步长通过 1e-5；每组至少 3 个步长同时通过图像相对 L2 和标量门。

D2B_FORWARD_ADJOINT_PASS 1 46 2
