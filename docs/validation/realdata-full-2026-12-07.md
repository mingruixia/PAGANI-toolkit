# PAGANI 3.0 双平台真实数据复核

2026-12-07，本机 Windows x64、WSL ResearchUbuntu，共用 RTX 3080 Ti。两个开发预发布包都来自提交 `244487d`，下载后核对了 GitHub 公布的 SHA-256。Linux 压缩包为 `f4f95f2eb2c35136e483cd949a09dbabd8b69700b56d35574d616c273e342a41`，Windows 压缩包为 `bb6da4d2fe9d088e22fd28cca59b4d2149248898281cebe48af8f886af78c3ae`。[构建记录](https://github.com/mingruixia/PAGANI-toolkit/actions/runs/47243507032)

## 输入和运行方法

从 M11 八名真实被试取第一名，复用预处理后的 4 mm BOLD（500 帧）和组灰质掩模，掩模阈值 0.2。两平台从相同的输入独立建网，输出目录分开。全程使用包内无权计算程序，随机种子 12345，Lp 和 Cp 各使用 10 张度保留随机网络。局部效率及同配系数取观测网络。Windows 按 Linux 示例相同的参数顺序调用 Windows 包内程序，最终使用同次构建的 Python 导出器读取 Windows 结果。[输入预处理](../VALIDATION_REPORT.md)

| 运行 | 节点与密度 | Linux 墙钟 | Windows 墙钟 |
|---|---|---:|---:|
| 随包示例 | 在掩模内按 NumPy C 顺序展平，以种子 20261207 无放回抽取 1,024 个体素。直接运行原包 `example_pipeline.sh --full`，5% 和 10% | 4.22 秒 | 2.77 秒 |
| 完整体素掩模 | 19,574 节点，按项目历史设置取 0.5% 和 1%。逐步调用 full 的所有程序，仅调整建网密度 | 39.23 秒 | 40.54 秒 |

时间覆盖建网、所有指标、NIfTI 转换和 TSV 导出，每组各一次。完整掩模的 Linux 用时含逐步调用 WSL 的开销。运行顺序为 CUCorMat、CUBFW_Lp、Cp、SmallWorldProperty、Degree、LocalEfficiency、Assortativity、ConvertNII 和 export_summary.py。按包内脚本复跑完整掩模时，将 CUCorMat 末尾参数设为 `s 0.5 1`。

## 结果

每组各有 2 个 CSR、16 个文本、6 个节点二进制和 6 个 NIfTI，另有一张 TSV。四张图的 CSR 与节点二进制逐字节相同，所有文本数值、NIfTI 体素和仿射矩阵逐项相同。两张 TSV 各有 2 行数据、每行 10 个字段均已填写，各自与 Windows 表逐字节一致。[原包示例 TSV](realdata-2026-12-07-example.tsv) · [完整掩模 TSV](realdata-2026-12-07-native.tsv)

| 完整掩模密度 | 无向边 | 全局效率 | Lp | Cp | 平均局部效率 | 同配系数 | 小世界 σ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5% | 957,805 | 0.16595839 | 6.02561 | 0.309865 | 0.441436 | 0.44223867 | 3.14917 |
| 1% | 1,915,610 | 0.29334539 | 3.40895 | 0.337267 | 0.521609 | 0.36865760 | 2.99216 |

σ 从每张图的 `_smallWorld.txt` 读取。作为用户指南的尺度示例，另将同一掩模中的体素按原始图像网格索引整除 5 分组，对每组体素的 500 帧时间序列逐帧取均值。保留全部 343 个非空空间区域，用同一 Windows 包在 1% 密度建无权图，得到 587 条边，全局效率 0.04239544，Lp 23.5874，Cp 0.248438，σ 2.04029。随机种子和随机网络数与体素流程一致。这是规则空间分区示例。不同解剖图谱或不同密度需要各自的参照。八名被试的历史范围来自本机 `build-v3-rc1-win/network-summary-check/observed-metrics/unweighted-summary.tsv` 的 1% 行。

本机日志、原始输出和时长记录保存在 `tests/_work/review-20261207/`。公共表中使用匿名图名。
