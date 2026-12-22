# neuronBridge 双平台发布手册

## 本地验收 0.1.0a3

同一工作树，CPython 3.12 x64，GTX 1050。候选目录 artifacts/stage5-candidate 含两个 wheel 和 SHA256SUMS。未提交工作树的结果不能代替最终标签构建。

|环境|wheel 平台|安装后 pytest|其他验收|
|---|---|---|---|
|Windows MSVC 2022|win_amd64|161 通过，8 跳过|28 项 DLL 检查、pip check、3 项 CUDA 规则|
|WSL2 Ubuntu 20.04|manylinux_2_31_x86_64|160 通过，9 跳过|离线恢复、auditwheel、pip check、3 项 CUDA 规则、4 种导入顺序共 20 次帧往返|

JUnit 文件位于 artifacts/stage5-dual/{windows,linux}/tests.xml。两端各有两个本地绘图示例的 Agg 警告。补齐 NEURONBRIDGE_DATA_ROOT 和 NEURONBRIDGE_ROKAE_URDF 可复测可选数据与机械臂场景。此次未重新跑 Windows 全量 CTest、源码包及便携包任务，未在 GitHub 上执行。其他 GPU 和 Linux 发行版待验证。

## 归档维护

以 dependencies/manifest.json 为准。安装 Git LFS，检出后运行 git lfs pull，再分别执行以下命令。校验失败先排查 LFS 指针、文件大小和摘要，不要直接改摘要放行。

~~~sh
python scripts/release_assets.py verify windows-x64-msvc
python scripts/release_assets.py verify linux-x86_64-gcc-cuda12
~~~

- Windows r1 ZIP 保持不变，用 scripts/package_dependencies.ps1 更新 Windows 项。Windows 含依赖源码包不应携带 Linux TAR。
- Linux r2 TAR 包含 126 个 Conda 包、23 个 SDK wheel、独立测试用 packaging wheel、Pinocchio 3.1.0 的 model.cpp 和 utils.cpp。更新时运行 bash scripts/package_linux_dependencies.sh SDK缓存目录 URDF源码目录 新版本.tar packaging文件.whl。缓存目录须含 conda、wheels 和 SHA256SUMS。将新文件放入 dependencies/bundles/linux-x86_64-gcc-cuda12，更新清单中的路径、版本、字节数及摘要，复跑验证。
- 在允许分发的仓库中同时提交 LFS 指针、清单及 .gitattributes，推送后用全新检出验证。公开仓库的 LFS 对象、源码及 Actions 产物也须在上传前审查再分发权。草稿门禁无法限制此前的仓库上传。

## Runner 配置

仅允许受信任的维护者和经过审查的引用使用隔离的自托管 GPU runner，避免在这些机器执行外部 PR。两端需要 Git LFS、可运行 nvidia-smi 的驱动和 neuronbridge-cuda 标签。

1. Windows / X64 安装 VS2022 C++、Windows SDK、CUDA 12.6、CMake、PowerShell 7 和 Windows PowerShell。setup-python 与 pip 需要网络或内部镜像。按 windows-cuda-release.yml 运行依赖恢复、CTest、wheel 验证、源码及便携包任务。
2. Linux / X64 使用 Ubuntu 20.04、GCC/G++ 9、libzmq3-dev、python3.12、micromamba、patchelf 0.19.1、GNU tar 和 sha256sum。配置仓库 Actions 变量 NR_TEST_PYTHON 为独立 CPython 3.12 的绝对路径，须支持 venv，不要指向 SDK。可在本地导出同名变量后运行 bash scripts/release_linux.sh。使用空的 NR_DIST_DIR，默认 artifacts/wheel-focal。保留日志中的临时路径便于排查。
3. 在 Settings 下创建 release 环境并配置必需审核人和受保护标签。未配置审核人时 environment 本身不会强制人工审核。

## 发布操作

1. 同步 VERSION 与项目元数据，执行 python scripts/check_release_metadata.py。先检查普通 CI，再从 Actions 手动运行 dual-platform-release，保持 create_draft 关闭。
2. 检查两个平台的报告，下载 neuronbridge-candidate-提交SHA。可用 sha256sum -c SHA256SUMS 复核。手工合并时运行 python scripts/release_assets.py collect inputs candidate v0.1.0a3，inputs 放两端解压的构建结果，candidate 使用新目录。仅允许版本一致的两个目标 wheel 进入候选。
3. 完成项目 LICENSE 和第三方再分发审查后，为已核验提交创建并推送匹配 VERSION 的 v 标签。设置仓库变量 NR_REDISTRIBUTION_APPROVED_TAG 为该标签。用 gh workflow run release.yml --ref v0.1.0a3 -f create_draft=true 触发标签重建，按实际版本替换标签。
4. 审核本轮候选及摘要后批准 release 环境。仅草稿任务取得 contents 写权限。人工确认草稿只含两个 wheel 和 SHA256SUMS，按版本设置预发布状态，再决定是否公开。清除本次授权变量。若验证失败则保留报告并修复，已发布标签不要覆盖。
