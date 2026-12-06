# Post-CCMP 清理执行

研究者要求忽略盘点之后的 4 个新增文件和 7 个保留文件身份变化，按已经生成的精确名单继续删除。删除集合没有扩大。那 4 个文件不在名单里，仍然留在仓库中。

精确计划仍是 `CLEANUP_EXACT_PLAN_PASS 648244 45`。45 个历史合同、依赖锁和执行配置已按原始字节复制到 `provenance/ccmp/`。28 份 manifest 引用的 6 个合同哈希和 6 个依赖锁哈希都能在这个新目录解析。manifest 本身没有改。现行运行时不加载 `provenance/ccmp/`。

随后逐条 `unlink` 了 648244 个文件或链接，没有跟随符号链接，也没有递归强删。空目录按深度 `rmdir` 了 314285 个。`chromocon_history` 已空并删除。删除账本 `deletion_ledger.jsonl` SHA256 `be24f6719a5cc4ff32bd61ca8a68055d4e95240c3d195a3922fe89bd0eafdc99`，126,449,814 字节。

删除后的核对：名单中的路径都不存在；17648 个保留条目都在，除删除前已经变化的 7 个保留文件外，身份没有新的偏差；没有新的悬空保留链接。七个基线哈希、完整依赖锁和 `fixed_hashes` 仍一致。`verify_official` 读到 28 个细胞、1288 条曲线，Vlocal 21。`release_state=CLOSED`，`em=false`，`P0_UNTESTED`。生产测试 28 passed，日志 `pytest.log`。正式评价三件套的字节没有变。

`reports` 的 `du` 从 34,561,744,896 字节降到 2,586,120,192 字节。账本合计逻辑删除 31,540,738,982 字节。`df` 已用空间减少 33,374,322,688 字节。`provenance` 的 `du` 是 425,984 字节。这些是实测，不是事先的估计。

外部评价没有跑成。命令按任务书使用执行目录作为输出，评价器在 `evaluate_registry` 要求输出必须位于 `reports/production_integration` 之下，抛出 `OUTPUT_SCOPE` 后退出码 1。没有改代码，也没有在仓库里另建评价目录。因此没有新旧 summary 的数值比较，不能打印 `POST_CCMP_CLEANUP_PASS`。删除本身已经完成；未完成的是这次外部回归评分。

主要删除量：`reports` 647,850 个文件、30,486,183,256 字节；`post_r6h_20261129` 12 个文件、944,676,244 字节；`research/homolog` 旧几何目录 142 个文件、71,837,552 字节。其余是历史根里的安装备份、配置和缓存。

源码审计包仍在本目录：`Chromocon_Post_CCMP_Source_Audit.zip`，SHA256 `3ff94fdb6227188cbf085b17d6117bb96294acd658a50ff5f767014d758422ce`。没有 commit。
