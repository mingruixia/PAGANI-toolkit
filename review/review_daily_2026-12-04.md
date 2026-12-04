# PAGANI 每日审查｜2026-12-04（周五，上海时间）

## 变更摘要与进展
对照 12 月 3 日报告：develop 从 592f730 推进到 33220d7，20 个文件变更。审查开始时唯一未跟踪项为 [今日验收补记](handling_2026-12-04.md)，未修改。Linux 包名支持预发布后缀，归档规范化排序和时间戳；TSV 导出改为临时目录内写入、原子替换并遵循 umask；稀疏路径测试加入稠密结果对照。历史完整版已单独保留。

据今日补记，同一 CI 归档的 Linux quick/full 示例均与追踪的 TSV 基准逐字节一致，上次报告中的“混用二进制”验收项可关闭。此项来自既有验收记录，非本轮重复下载或构建。大型真实数据性能仍待复测。

## 本次实测与错误处理
|检查|结果|
|---|---|
|Windows：python -m pytest -q -rs tests/test_summary_export.py|4 通过，1 项 POSIX 权限用例按平台跳过|
|WSL：wsl -e python3 tests/test_summary_export.py|5 项全部通过，包括 umask 权限用例。WSL 提示不转发 localhost 代理；本组离线测试不依赖代理。|
|Windows RTX 3080 Ti：加权稀疏效率专项|用现有 build-v3-rc1-win/package 跑 5 项。第一次全部在临时目录写全局效率文本时失败；改用工作区内唯一的 pytest 临时目录后，同一二进制、同一组用例 5/5 通过（9 项不在筛选范围）。覆盖空图、含孤立节点图、宽前沿、非对称边及权重。|

本次修复限于测试执行路径，未修改 ACL、源码或全局临时目录。现有证据不能确定系统临时目录写入失败的底层原因。无人值守审查可复用以下 PowerShell 命令，每次使用新目录，避免 pytest 清理其他任务的文件：

~~~powershell
$env:PAGANI_TEST_GPU='1'
$env:PAGANI_BIN=(Resolve-Path 'build-v3-rc1-win/package').Path
$t='tests/_work/review-gpu-'+[guid]::NewGuid().ToString('N')
python -m pytest -q --basetemp=$t tests/test_graph_metrics.py -k sparse_weighted_efficiency
~~~

## 代码质量与改进建议（按优先级）
1. **P2｜长运行失败时可能没有诊断摘要。** [benchmark_voxel_lp.py:206–231](../tests/realdata/benchmark_voxel_lp.py#L206-L231) 先做去噪、建图及图校验，再首次写 results.json。前段失败会留下已创建的目录，却没有结构化失败状态，同路径也无法直接重跑。建议从创建目录后即记录当前阶段，把失败处理扩展到建图前后；用缺少建图程序的测试验证能保存阶段和错误，而不碰原始数据。
2. **P2｜部分 Linux 包可能在昂贵计算后才报缺工具。** [example_pipeline.sh:31–53](../packaging/linux/example_pipeline.sh#L31-L53) 只预检目录和 Python 命令，未按 quick/full 模式验证每个必需程序可执行，也未提前验证导出器存在。建议在启动 CUCorMat 前一次列出缺项，用一个缺 LocalEfficiency 的模拟 full 包验证在建图前退出。
3. **P3｜避免将写入故障误判为数值回归。** 保留上述临时目录选择，并在测试失败时记录实际输出目录及输入包版本。正式发布前，在同一候选包上记录大图的节点数、边数、耗时、显存峰值及 CPU/GPU 误差；本轮小图通过不能替代该验收。

## 范围
本轮只跑导出与稀疏加权效率专项，未重编整个项目、未跑全套测试或大型真实数据，也未更改定时任务。
