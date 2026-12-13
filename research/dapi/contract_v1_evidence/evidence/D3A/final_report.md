# D3A profiled DAPI discrepancy

十个情景都是预设敏感性，没有按 DAPI 或 held-out 选择宽度。profile 差异不是已标定似然，也不是重建结果。

面板 174943，节点 {'GL4': 699772, 'GL8': 1399544, 'GL8x2': 2799088}。墙钟 1202.6 秒，RSS 1009060 KiB。

- strict+0.0: status `PROFILED` active `interior` gain `10761.9902460832` offset `5173.612485766101` D `0.4776163268781265` KKT `3.038929366384409e-16`
- strict+0.1: status `PROFILED` active `interior` gain `11684.222162037613` offset `5145.152282382658` D `0.47596367459259664` KKT `6.868663912072293e-17`
- strict+0.15: status `PROFILED` active `interior` gain `12678.34303734378` offset `5115.048415882451` D `0.4742809398031329` KKT `4.734409970888895e-16`
- strict+0.2: status `PROFILED` active `interior` gain `13893.773609528695` offset `5079.086374550582` D `0.47236964690093447` KKT `1.5007434498424633e-15`
- strict+0.27: status `PROFILED` active `interior` gain `15864.170198817925` offset `5022.8011850736075` D `0.46961480071027856` KKT `5.811284194927435e-16`
- revised+0.0: status `PROFILED` active `interior` gain `9967.942396484219` offset `5197.614081796819` D `0.47892253266613183` KKT `5.828507368304088e-16`
- revised+0.1: status `PROFILED` active `interior` gain `11013.637426960557` offset `5164.845527227576` D `0.47696208265818574` KKT `3.40151061835655e-16`
- revised+0.15: status `PROFILED` active `interior` gain `12094.917736149357` offset `5131.630775893411` D `0.4750488727421224` KKT `1.3792567509714282e-15`
- revised+0.2: status `PROFILED` active `interior` gain `13381.44239876186` offset `5093.054260285949` D `0.4729364604122187` KKT `7.660335344162341e-16`
- revised+0.27: status `PROFILED` active `interior` gain `15423.7968096935` offset `5033.9938879632755` D `0.4699597539180668` KKT `1.6083846024688586e-15`

正比例缩放预测不改变 D_prof，因此这个差异不能单独约束 DNA 质量或核外逃逸。Vlocal 曲线上再加同一 sigma_chr 可能双计未分辨结构。常数预测的 D 是 0.5；这十个情景的 D 约 0.470–0.479，对应的 R² 约 0.04–0.06。数值通过不表示观测模型已经成功，也没有选择宽度。

方向 A 的四个步长都在 `gradient_checks.csv`。strict+0 有 2 个步长通过 1e-5，其余情景有 3 或 4 个通过。

D3A_PROFILED_OBSERVATION_NUMERICAL_PASS 1 46 10
