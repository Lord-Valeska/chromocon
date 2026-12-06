# CCMP v3 / v4 / AB addendum 最终增量归档

日期：2026-11-26。本轮只做三个 ZIP 的核验、增量归档和三份单元测试。没有新 solver，没有 837 细胞实验，没有重新训练，没有重跑完整外部 tracing calibration，没有启动 R73。没有读取 Chromocon held-out XYZ。没有修改 Initialization、Dataset、Evaluation、PreEM、Scientific Design 或生产 `engine.py`。

## 1. 三个 ZIP 的 SHA256

上传文件名带有短后缀，字节与任务书给出的哈希一致。

| 包 | 路径 | SHA256 | 结果 |
|---|---|---|---|
| v3 | `uploads/CCMP_v3_only_aa0a.zip` | `21ad71108932826c828752fcfb6423e6cc25aa01bbb8b8ee153f944e84d22e63` | 一致 |
| v4 | `uploads/CCMP_v4_only_8331.zip` | `f7c898259d43748b33fcc98e49376a82ceccdfd3f20ed20ae65be3fdb46d8507` | 一致 |
| AB addendum | `uploads/CCMP_addendum_ab_only_2526.zip` | `409bfe38415a4a462d95a1b86aecf941932c7cb9341fd3cef41ac667797b2120` | 一致 |

内部归档清单逐文件核验，内容不匹配数为 0。清单路径基准是 `CCMP_Polymer_Calibration/`。

| 清单 | 研究文件数 | 未列入的 ZIP 文件 | 清单中缺失的成员 |
|---|---|---|---|
| `SHA256_v3_archive.txt` | 64 | 0 | 0 |
| `SHA256_v4_archive.txt` | 66 | 0 | 0 |
| `SHA256_addendum_ab_archive.txt` | 48 | 0 | 0 |

Research Agent 原有清单的路径基准也是包根下的相对路径，不含 `CCMP_Polymer_Calibration/` 前缀。`v4/SHA256_v4.txt` 有 65 条，不含它自己；与归档清单去掉自身后逐条哈希相同。`v4/addendum_ab/SHA256_addendum.txt` 有 47 条，同样不含自身，与归档清单一致。

三份归档清单已复制到 `research/polymer/ccmp_split_archive/`。来源表是同目录的 `SOURCE_ZIPS.tsv`。

## 2. 归档路径和文件数量

解压时去掉 `CCMP_Polymer_Calibration/` 前缀，放入已有的 `research/polymer/`。没有新建 `CCMP_Polymer_Calibration/` 目录。

| 版本 | 路径 | 文件数 |
|---|---|---|
| v1 + v2 历史校验清单 | `research/polymer/SHA256SUMS.txt` | 142 条，全部仍与磁盘一致 |
| v2 目录 | `research/polymer/v2/` | 49 |
| v3 | `research/polymer/v3/` | 64 |
| v4，不含 addendum | `research/polymer/v4/` 中 addendum 以外 | 66 |
| AB addendum | `research/polymer/v4/addendum_ab/` | 48 |

v4 目录合计 114 个文件，等于 66 + 48。

## 3. 全部文件完整性

归档清单中的 64 + 66 + 48 个文件在写入后按清单重算 SHA256，不匹配数为 0。三个清单副本与 ZIP 内原文哈希相同。

## 4. v1/v2 未被修改

归档前对 `research/polymer/` 下 181 个非 `__pycache__` 文件做了 SHA256 快照。归档和测试之后，这 181 个文件的哈希差为 0，缺失数为 0。其中 `SHA256SUMS.txt` 的 142 条历史路径全部仍匹配。v3、v4 和 addendum 的目标路径在写入前都不存在，没有覆盖。

单元测试曾在 v3、v4 和 addendum 下生成 `__pycache__`。这三个字节码目录已删除。v2 的 `ccmp_v2_model` 字节码修改时间仍是测试之前，对应源文件哈希未变。

## 5. 18 项单元测试

工作目录：`/data/projects/VirtualGenome/chromocon/research/polymer`。

环境：Linux 6.17.0-1020-gcp x86_64；`/data/envs/gjepa/bin/python -I`；Python 3.11.15；numpy 1.26.4；scipy 1.14.1。线程变量 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`NUMEXPR_NUM_THREADS=1`。没有改研究源码或参数。

| 命令 | 退出码 | 耗时 | 通过项 |
|---|---|---|---|
| `python -I v3/code/test_ccmp_v3_pc.py` | 0 | 3.438 s | 6 |
| `python -I v4/code/test_ccmp_v4_bounded.py` | 0 | 0.644 s | 5 |
| `python -I v4/addendum_ab/code/test_ccmp_v4ab_amp.py` | 0 | 2.063 s | 7 |

合计 18 项，全部打印 `PASS`。三份测试通过相对 `__file__` 找到 `v2/code/ccmp_v2_model.py` 和 v4 结果，不依赖 `/home/user/ab_compaction_calibration`。

v3 输出：`test_prolongation_and_complements`、`test_lifting_formula_and_minimality`、`test_position_contrast_constraints`、`test_matheron_equals_direct`、`test_ess_vs_importance_sampling`（ESS 0.0675，IS 0.0695）、`test_no_cluster_reduces_to_A`。

v4 输出：`test_psd_and_bound`、`test_loglik_matches_mvn`、`test_matheron_moments`、`test_legacy_wrapper`、`test_lifting_interface`（FIT res 1.3e-15）。

addendum 输出：`test_reduces_to_v4`、`test_analytic_init`（b_A^2 = 0.4850，b_B^2 = 1.3899）、`test_logb_profile`、`test_boundary_continuity`、`test_psd_and_bound`、`test_loglik_and_fit`（FIT res 6.7e-16）、`test_shuffle`。

## 6. 判决记录的位置

研究判决写在 `research/polymer/ccmp_split_archive/ARCHIVE_NOTE.md`。推荐候选参数是 `research/polymer/v4/code/ccmp_params_v4_candidate.json`。addendum 的 NO_GO 参数文件保留在归档中，不进入生产配置。

## 7. 未解决的归档或复现问题

文件核验和这 18 项单元测试没有失败。完整外部 tracing calibration 按任务没有重跑。v3/v4/addendum 的分析脚本仍把根目录写成 `/home/user/ab_compaction_calibration`；若要重跑那些脚本，需要按 v1/v2 README 的符号链接方式使用，本轮没有改这些路径。

科学上仍未解决的限制留在归档说明中：PGP1f nuclear anisotropy transfer、translation prior、ESS convergence、局部 lifting 几何恢复、predictive uncertainty undercoverage、超长染色体 territory mismatch、Level 2/3 relaxation 最终设计。

## 8. 合同和生产代码

本轮写入只发生在 `research/polymer/v3/`、`research/polymer/v4/`、`research/polymer/ccmp_split_archive/` 和交接记录。写入后复算：

| 文件 | SHA256 |
|---|---|
| `docs/contracts/Chromocon_Official_Initialization_Contract_v1.0.md` | `068b083efeead6e6c49efc6f119878c71f594cf78bebc9c3d224b3a18f309434` |
| `docs/contracts/Chromocon_Official_Dataset_Contract_v1.0.md` | `0b93c8f3217dbec2a3c83b98821002c2d71b7f288d585620ca2e6d45dde59c6d` |
| `docs/contracts/Chromocon_Official_Evaluation_Contract_v1.0.md` | `eb5ee4838eaec1e5a96e2743e8b3ee68fdaced7b31599643dab1813001daf8e6` |
| `docs/contracts/Chromocon_Official_PreEM_Contract_v1.0.md` | `3e58e332853f013a802e52c9f29ec6c3638acea069b667a4901f823eb8d37d1d` |
| `reports/round4/b1_chunked_joint_training/engine.py` | `0093ccc9edd9e47b7c397c71627c30b356f33472052ba9942bf8c748d0730090` |

这些哈希与归档前相同。`PRODUCTION_ADOPTION=PENDING_FINAL_DESIGN_APPROVAL`。本轮到此结束。
