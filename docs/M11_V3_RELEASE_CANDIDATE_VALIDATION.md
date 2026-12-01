# PAGANI v3.0.0-rc.1 候选发布验收

2026-11-21 完成。候选包基于本地 `develop` 的 `17d07f9` 和 M10–M11 改动构建。软件版本为 3.0.0，候选归档使用 `rc.1` 标记。Windows 为解压即用的 x64 ZIP，Linux 为 x86-64 命令行 tar.gz。

## 验收结果

**2026-11-23 确认，v3.0.0-rc.1 发布前验收通过。** 以已通过的本机测试为准。Windows Sandbox 和独立 Windows 环境复测从本次发布验收范围中取消。

| 验收项 | 环境 | 结果 |
|---|---|---|
| Windows 便携部署与 CPU 复跑 | 本机 Windows x64 build 26300，子进程只继承系统 PATH | 解压启动主窗口，从包内加载 Qt 和 VC++ DLL。预建 CSR 的 GUI 与独立批处理 32/32 文件逐字节一致 |
| Windows CUDA 建网 | 本机 Windows x64 build 26300，RTX 3080 Ti | 从两份合成 NIfTI 独立建网，GUI 与脚本 32/32 文件逐字节一致 |
| Linux CPU 部署 | 独立 Rocky Linux 8.9 容器，glibc 2.28 | 从归档解压，包内程序的动态依赖均可解析。无权与加权 CPU 批处理通过 |
| Linux CUDA 批处理 | Ubuntu 24.04.5 LTS / WSL2，RTX 3080 Ti | 从同一归档解压，CUDA 建网和加权介数批处理通过，两图 CPU 与 CUDA 介数逐节点一致 |
| 构建回归 | Windows Qt 5.15.2、MSVC 19.34、CUDA 12.6.2；Linux Rocky CUDA 12.6.3、GCC Toolset 12 | Windows CTest 3/3，Linux CTest 1/1 |

Docker Desktop 的 GPU 透传路径可以枚举显卡，但独立 CUDA Driver API 探针的 `cuInit(0)` 返回 500（`named symbol not found`），同一探针在原生 WSL 返回 0 并枚举到 1 张设备。Linux GPU 验收采用可正常初始化的原生 WSL 路径。

## 数值与复现

两名合成被试各有 48 个时间点，分别使用 `.nii` 与 `.nii.gz`。每图 56 个节点、277 条无向边，掩模阈值 0.2、目标密度 18%。两类网络使用种子 12345，每图 3 个随机网络。验收覆盖局部效率节点值、全局均值和归一化结果、同配系数、富人俱乐部、加权介数与 NIfTI 映射。

四个运行场景合计检查 16 张图，CSR 拓扑均与独立 Pearson 参考一致，加权边权最大绝对差 2.38e-07。Linux CPU 与 CUDA 的加权介数最大逐节点绝对差为 0。同时复算随机归一化比值，核对两种模式的富人俱乐部度阈值、孤立节点的介数及 NIfTI 体素映射。

候选验收发现 GUI 和导出脚本原先会分别取随机种子。修复后，在同一会话按相同设置运行和导出时共用种子，重载脚本会恢复其种子。Windows 复测在 GUI 保存后清除外部种子，并使用独立命令进程运行导出的脚本，确认双方读取脚本中的 12345。显式设置有效的 `PAGANI_SEED` 仍可覆盖默认种子。

### Windows 两名被试合成数据耗时

| 环境 | 无权 GUI | 无权批处理 | 加权 GUI | 加权批处理 |
|---|---:|---:|---:|---:|
| 本机 Windows（预建 CSR） | 2.58 秒 | 0.33 秒 | 2.46 秒 | 0.52 秒 |
| Windows RTX 3080 Ti（含建网） | 3.57 秒 | 1.27 秒 | 3.08 秒 | 0.62 秒 |

墙钟时间包含进程启动，GUI 耗时还包含保存与重载脚本。8 名真实被试的耗时见项目报告 `docs/M11_RELEASE_REALDATA_VALIDATION.md`。

## 交付文件

- Windows 和 Linux 安装归档、复测材料以及所有归档的 SHA-256 位于 `dist/v3.0.0-rc.1/`。
- 复测材料含合成 NIfTI 与独立参考 CSR、Windows 验收工具、Linux 批处理、复测说明、实际导出脚本、数值差异、日志与文件哈希。

| 包 | SHA-256 |
|---|---|
| PAGANI-Toolkit-3.0.0-rc.1-win64.zip | `88fc2df676e7a70314cbbd125ac7374c0109618df863176b8b176fc1b7bae3bb` |
| PAGANI-Toolkit-3.0.0-rc.1-linux-x64.tar.gz | `86ac7b09f17c594360fb332ca8af4f581e29a9b800b606c0d5369a47f826a442` |
