# M1 · 旧机退役前的恢复演练

仅做迁移。H6F 暂停。主仓与所有既有研究现场只读。先读主仓 AGENTS.md、ACTIVE_MANIFEST.md。两端从 GitHub 用 HTTPS 在主仓外独立 clone 本分支，需 gh 对 Lord-Valeska/chromocon 有写权限、git 提交身份、Python ≥3.11、Linux、足够存放完整派生资产副本和一卷的空闲空间。工作目录为 clone 路径加 .m1-work，权限 700。勿在主仓内操作。工具和 READY.json 随分支保存，未加密分卷只能留在未发布 Release 草稿中。禁止发布、合并、删除、强推、上传原始数据、环境、凭证、未登记内容或旧评价。禁止启动科学计算。

## 旧机

在临时 clone 的 transfer/M1 下执行 bash run.sh push。工具从锁定的 R3 执行包、回包与 main 的 28 份资产锁重建清单。读出 4,188 项依赖，排除原始输入和已跟踪的文件。保护的派生划分只按字节校验，不读为表。上传后强制重新从远端下载全部分卷至空目录，按白名单恢复，逐文件验 SHA-256、大小、版本、原清单，再向本分支提交只含索引和摘要的 READY.json 并读回。此为数据恢复演练，未测试异机环境和另行迁移的原始数据。

必须检查工作目录 source 下 summary.json、worktree.private、unmapped.private.json、errors.private.json、runtime.private.json 和 git stash、未推送提交、主仓外的独有脚本或缓存。核对 28 个 Step0、1,288 个参考库、21 个 Vlocal、DAPI、固定划分与 R3 回包。记录 Python 与依赖版本、系统库、编译器、steric.so 依赖，私下交回无凭证环境版本清单以便重建。只报告额外资产类别、数量和大小。如有未备份的重要资产、未提交修改、未推送历史、环境版本未记全或任何错误，明确阻断退役，禁止自行扩大范围。切勿删除现场或关机。

回传 M1_UPLOAD_VERIFIED、M1_REMOTE_VERIFIED 整行、清点结果和新机命令。网络中断在原目录用同一命令续传。若仅剩 READY.json 提交或推送失败，核对 verified.json 和本地提交，仅重试该回执的正常推送，确认远端 HEAD 与回执逐字节相同。禁止更换草稿绕过异常。旧 M1 若已创建草稿，先核对既有工作目录和草稿，复用原已认证的工作目录（新 clone 同级的 .m1-work 目录应为对应旧 m1-work 的完整私有副本），不重复上传。

## 新机

在主仓外 clone 相同分支，核对提交和 READY.json 摘要与旧机回执，执行 bash run.sh pull。保留已另行传输的 data/ 和 prepared/，工具按需 clone main、下载、校验、禁止覆盖冲突。M1_TARGET_VERIFIED 才表示登记资产、原始输入与核心环境检查通过。另核 pyarrow、Torch、系统库、编译器和 steric.so。若环境未齐，先恢复文件后按旧机记录重建，重新运行 pull。未获用户放行不得启动 H6F、清理草稿或删除迁移分支。
