# M11 局部效率 Qt GUI 验收

2026-11-21，使用 Windows x64 Release、Qt 5.15.2、CUDA 12.6.2 和 RTX 3080 Ti。局部效率计算在 CPU 上执行，建网在 GPU 上执行。

## 界面与输出

| 选项 | 文件 |
|---|---|
| Global Metrics 中的 Mean local efficiency | `*_leff.txt`，首行为观测均值 |
| Nodal Metrics 中的 Local efficiency | `*_leff.nm` 和掩模映射后的 `*_leff.nii` |
| Global Metrics 中的 Normalize local efficiency to random networks | `*_leff_norm.txt`，观测均值除以随机网络均值 |

三个选项可以独立勾选。随机归一化复用界面的 Random networks，要求 1–100,000 个随机网络。如果同时勾选观测均值，`*_leff.txt` 在首行后列出各随机网络的均值。加权模式默认使用原始权重，勾选 Scale local efficiency weights by maximum 后，对每张图按其最大边权缩放。节点输出和建网使用掩模。在已有 CSR 上仅计算均值或归一化时可直接执行。

## 完整流程

验收驱动通过实际的 Qt Save Script、Load Script 和 Run 入口操作。导出后先修改网络类型和局部效率选项，再重新加载并检查恢复值。运行顺序为 CUCorMat 建网、LocalEfficiency 计算和 ConvertNII 转换。另用 Windows `cmd.exe` 直接执行导出的脚本，从空网络目录复跑。两次运行显式设置相同的 `PAGANI_SEED=4242`。无窗口验收驱动自动处理完成通知，数值和脚本均由正常 GUI 流程产生。

每种模式使用 2 名合成被试、140 个掩模内节点、10% 和 20% 两档稀疏度，含组网络。各网络生成 3 张度保留随机网络。对同一张 CSR，使用 NetworkX 的邻居子图效率核验无权节点值，使用独立的 SciPy 全对最短路公式核验加权节点值。重建同一批随机网络，核对每张随机图均值和归一化比值，并验证 NIfTI 掩模内逐体素值和掩模外零值。

| 模式 | 网络数 | GUI 与批处理逐字节一致的文件数 | 节点最大绝对误差 | 全局均值最大绝对误差 | 归一化最大绝对误差 |
|---|---:|---:|---:|---:|---:|
| 无权 | 6 | 30 | 2.97 × 10⁻⁸ | 2.68 × 10⁻⁷ | 2.20 × 10⁻⁶ |
| 加权，按最大边权缩放 | 6 | 30 | 2.97 × 10⁻⁸ | 2.72 × 10⁻⁷ | 4.98 × 10⁻⁶ |

Qt 控件与流程测试通过。局部效率与 GUI 聚焦回归 27 项通过，Windows 全量 pytest 回归 152 项通过、25 项按配置跳过。另验证了旧脚本缺少局部效率字段时默认关闭新选项，以及随机归一化时对非法随机网络数的拦截。

项目内 `tests/_work/m11_local_efficiency_gui/` 保存 `workflow-acceptance.json`、逐图哈希、原生批处理、Qt 日志、批处理输出和 JUnit 记录。JSON 中的 `evidence_path` 指向这次通过的验收目录。

