# CCMP polymer calibration 最终归档说明

日期：2026-11-26。外部 CCMP polymer calibration 研究已经结束。本说明只记录归档后的研究判决。它不是 Initialization Contract、Dataset Contract、Evaluation Contract、Scientific Design 或生产配置。

归档根目录是已有的 `research/polymer/`。v1 仍在该根目录，v2 仍在 `research/polymer/v2/`。本次新增 `research/polymer/v3/`、`research/polymer/v4/` 和 `research/polymer/v4/addendum_ab/`。三个拆分包的哈希清单在本目录。

## 判决

- CCMP-v3 Position–Contrast conditioning：`SUPPORTED`。
- H¹ lifting：`GEOMETRIC_PROPOSAL_ONLY`。这不是已标定的细尺度 polymer shape。
- CCMP-v2 random increment scaling：`UNBOUNDED_DIFFUSION`。这是历史模型。
- CCMP-v4-N：`PREFERRED_BOUNDED_POLYMER_CANDIDATE`。
- CCMP-v4-AB：`NOT_ADOPTED`。
- CCMP-v4 warp-compensated AB：`NOT_ADOPTED`。
- v4 AB amplitude compensation addendum：`NO_GO`。
- `EXTERNAL_POLYMER_CALIBRATION_RESEARCH=COMPLETE`。
- `PRODUCTION_ADOPTION=PENDING_FINAL_DESIGN_APPROVAL`。

推荐候选参数只来自 `research/polymer/v4/code/ccmp_params_v4_candidate.json`。`research/polymer/v4/addendum_ab/code/ccmp_params_v4ab_amp_candidate.json` 是 NO_GO 参数，不得进入生产配置。

## 尚未解决的限制

- PGP1f nuclear anisotropy transfer。
- Translation prior。
- ESS convergence。
- 局部 lifting 几何恢复。
- Predictive uncertainty undercoverage。
- 超长染色体 territory mismatch。
- Level 2/3 relaxation 最终设计。

研究归档不等于正式生产采纳。科学设计的正式采纳等待研究者统一批准。
