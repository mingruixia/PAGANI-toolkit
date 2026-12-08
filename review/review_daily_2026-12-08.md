## 审查日期

2026-12-08（周二，Asia/Shanghai）。

对比基线：[2026-12-04 每日审查](review_daily_2026-12-04.md)、[2026-12-07 周度全面审查](review_weekly_2026-12-07.md) 及 [周审处理记录](handling_2026-12-07.md)。当前分支 `develop` HEAD 为 `b49f80b`（2026-12-07 13:22 +08:00），工作区无未提交变更。

---

## 变更摘要

自 12 月 4 日审查以来共有 2 次提交（共 14 个文件修改，无 `src/` C++/CUDA 变更）：

1. **`244487d`（2026-12-04 09:26）—— Linux 示例依赖预检与基准故障持久化**
   - `packaging/linux/example_pipeline.sh`：在调用 `CUCorMat` 建网前，按 `quick` / `--full` 模式一次性检查全部必需可执行程序（含 `LocalEfficiency`、`Assortativity`）、`export_summary.py` 可读性及 `python3`，缺失时统一列出并立即退出。
   - `tests/realdata/benchmark_voxel_lp.py`：引入 `checkpoint(phase, status)` 原子更新机制（写入 `results.json.tmp` 后 `replace` 到 `results.json`），覆盖 `package_preflight`、`input_preparation`、`graph_construction`、`graph_validation`、`gpu_lp`、`node_validation`、`cpu_reference`、`complete` 全阶段；捕获 `Exception` 与 `KeyboardInterrupt` 并记录 `error_type` 和错误详情。
   - `review/handling_2026-12-04_2.md`：记录 60,000 节点 / 3,000,000 无向边真实数据加权稀疏 Lp 对拍结果（CPU 48.84 s vs 稀疏 GPU 44.89 s，节点效率最大绝对差 0，全局效率差 `6.94e-17`，两端 `Lp = 10.0734`）。

2. **`b49f80b`（2026-12-07 13:22）—— 3.0 双平台真实数据验证与周审闭环**
   - `CHANGELOG.md`：补充 `example_pipeline.sh` 建网前依赖预检说明。
   - `docs/USER_GUIDE.md`：新增 `Repeat a Windows GUI release check` 手动验收步骤、`Interpreting magnitudes across node definitions`（19,574 体素 vs 343 空间区块在 1% 密度下的 `Eg / Lp / Cp / sigma` 实测参照），以及 Windows 260 字符路径限制排障条目。
   - `docs/VALIDATION_REPORT.md`、`docs/validation/realdata-full-2026-12-07.md` 及两份 TSV：补齐第 7 节 `PAGANI 3.0 metrics and packages` 总表，记录提交 `244487d` 的 Windows 与 Linux 发行包在 1,024 节点（5%/10%）与 19,574 节点（0.5%/1%）真实数据上的逐项一致性验证。
   - `tests/test_summary_export.py`：在 `test_weighted_success_and_missing_weights` 中补充五项观测指标文件齐全时的十列精确比对（含多行 `_Lp.txt` 取首行与 `nan` 同配系数）。

**历史遗留问题核查**：复核 [12 月 1 日完整版审查](review_daily_2026-12-01_full.md) 列出的 7 项 M9 代码问题，当前 `src/` 中均已妥善修复（硬编码硬件指纹已移除、`kMinimumGpuSpeedup = 1.10` 已具名、`delta` 快照清零与隔离率 5% 分桶均已注释、路径不可达报错信息已修正、`--threads 0` 语义已写入用法说明）。

**本次实测验证与执行环境诊断**：
- 排查了前序自动运行报错的原因：(1) `run_code` 子进程在未显式配置环境时，Qt 的 `QTemporaryDir` 因缺少可解析的临时目录根而返回空路径；(2) 旧构建目录 `build-v3-rc1-win/package` 编译于 12 月 1 日 `20:55–22:39`，早于 `e` 标志提交，需指向 12 月 7 日解压的候选包 `tests/_work/review-20261207/packages/PAGANI-Toolkit-3.0.0-win64` 并同时设置 `PAGANI_TESTBIN`。已清理前序中断遗留在 `tests/_work/` 下的 3 个临时目录。
- **全量 GPU 回归套件**（`PAGANI_TEST_GPU=1`，RTX 3080 Ti）：**185 passed, 3 skipped**（102.74 s）。
- **全量 CPU 回退套件**（不设 `PAGANI_TEST_GPU`）：**154 passed, 32 skipped**（20.26 s）。
- **GUI 端到端测试** `tests/test_pipeline_e2e.py`：GPU 模式 **2 passed**（4.70 s），CPU 替换模式 **2 passed**（3.88 s）。
- **Qt C++ 单元测试**：`test_gui_pipeline.exe` **通过**（exit 0），`test_gui_bc_widget.exe -platform offscreen` **通过**（exit 0）。
- **WSL POSIX 回归**：`wsl -e python3 tests/test_summary_export.py` **5 passed**（含 `umask` 027/077 权限检查）。

---

## 代码质量问题

1. **`packaging/release_notes.py:24` — GitHub 发布说明文档链接硬编码 `blob/master/docs/`，在 3.0 标签发布时会产生 404 死链（P1，潜在发布缺陷）**
   - 现状：`CHANGELOG.md` 第 14 行包含相对链接 `[Local validation](docs/GLOBAL_EFFICIENCY_SPARSE_LP.md)`，而 `release_notes.py` 将 `](docs/` 替换为 `](https://github.com/mingruixia/PAGANI-toolkit/blob/master/docs/`。由于 3.0 新增文档（如 `GLOBAL_EFFICIENCY_SPARSE_LP.md`）尚未合入 `master`（或以 tag 发布时 `master` 分支未必同步），生成的 GitHub Release 页面链接可能指向不存在的路径。
   - 影响：打 `v3.0.0-rc.2` 或 `v3.0.0` tag 自动触发 `.github/workflows/build.yml` 的 `publish` 任务时，Release Notes 中的验证文档链接失效。

2. **`packaging/make_package.ps1:2-8, 30` — Windows 打包脚本与 Linux `make_package.sh` 存在两处发布一致性缺口（P2，打包一致性）**
   - 缺口 A：`make_package.sh` 已支持预发布后缀（`PAGANI_PACKAGE_SUFFIX` / 第三参数）并拷贝 `docs/validation/` 目录（行 7、32），而 `make_package.ps1` 既不支持后缀参数，也未拷贝 `docs/validation/`。
   - 影响：Windows 压缩包内的 `docs/VALIDATION_REPORT.md` 和 `docs/USER_GUIDE.md` 引用了相对路径 `validation/realdata-full-2026-12-07.md` 与 `validation/*.tsv`，用户在离线解压的 Windows 包内点击这些链接会找不到文件。

3. **`README_zh.md:44-47` 与 `README.md:27-30` — 3.0 新功能概览遗漏近期核心特性（P2，文档同步）**
   - 现状：两份 README 的 3.0 简介仅提到局部效率、加权介数、同配系数、富人俱乐部与随机种子复用，未提及 **全局效率直接导出（`e` 标志）**、**大网络稀疏加权最短路径（`--sparse`）** 以及 **跨平台十列网络汇总表导出（GUI Export Summary / `export_summary.py`）**。同时 `README_zh.md:27` 仍写有“请配套使用支持输出标志 `e` 的 `CUBFW_Lp`”这一过渡期提示，正式包中工具本身已内置支持，容易让用户误以为需要额外下载组件。

4. **`src/apps/lp_main.hpp:48-76` 等 CLI 写入路径與 MSVC 窄字符 `MAX_PATH` 限制（P2，可用性与健壮性）**
   - 现状：周审处理记录已复现 Windows 输出绝对路径达到 260 字符时 `std::ofstream` 打开失败并仅报 `cannot write <path>`。目前已在 `USER_GUIDE.md` 增加排障提示，但所有 C++ CLI 工具在链接时未嵌入 `longPathAware` 应用清单，且窄字符串 `std::ofstream(std::string)` 受限于 Win32 ANSI 路径解析，报错时也不包含 `errno` / `std::generic_category().message(errno)` 或路径超长提示。
   - 影响：BIDS / fMRIPrep 数据集常见深层目录与长文件名（如 `sub-xxx_ses-xxx_task-rest_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold`），拼接 `_global_efficiency.txt` 后极易触及 260 字符上限。

5. **`tests/realdata/benchmark_voxel_lp.py:16, 224-228` — 未使用导入与 Windows 可执行权限检查语义（P3，代码整洁度）**
   - 现状：第 16 行 `import shutil` 在 `compare_cpu` 中有使用，但第 224 行 `os.access(path, os.X_OK)` 在 Windows 上恒为真（仅检查文件存在性，不检查后缀或 PE 头），注释或实现上无大碍但跨平台语义略有差异；第 238–243 行 `ap=argparse.ArgumentParser(...)` 缺少运算符两侧空格，与文件其余 PEP 8 风格不一致。

6. **`docs/VALIDATION_REPORT.md:5` 与 `docs/validation/realdata-full-2026-12-07.md:33-34` — 验证溯源元数据细节（P3，文档严谨性）**
   - `VALIDATION_REPORT.md` 标题已改为通用名，但第 5 行顶栏仍仅标注 `Date: 2026-10-17 · build: develop @ ff0c91a`，建议注明第 1–5 节对应 2.1/2.2、第 6–7 节对应 3.0。
   - `realdata-full-2026-12-07.md` 中八名被试 1% 密度范围引用了未入库路径 `build-v3-rc1-win/network-summary-check/observed-metrics/unweighted-summary.tsv`，外部读者无法在仓库内直接核对该表。

---

## 进展评估

- **里程碑完成度**：12 月 4 日日审与 12 月 7 日周审提出的全部发布前阻塞项（Linux 管道预检、基准脚本阶段化原子落盘、CHANGELOG 补全、3.0 验证总表、双平台 19,574 节点真实数据对拍、用户指南量级参照与 GUI 手动验收步骤）均已高质量落地并入库。
- **质量状态**：最新打包产物通过了全部 185 项 GPU/CPU Python 集成测试、2 项 GUI 端到端脚本测试、2 个 Qt C++ 单元测试程序及 5 项 WSL POSIX 导出测试，零失败。
- **发布就绪度**：核心算法、GUI 与 Linux CLI 包均已具备 `3.0.0-rc.2` / `3.0.0` 发布条件；仅剩少量打包与发布脚本边角问题（Release Notes 链接分支名、Windows zip 内 `docs/validation/` 漏拷）建议在打正式 tag 前收口。

---

## 改进建议（优先级排序）

1. **[P1] 修复 `packaging/release_notes.py` 中的文档链接目标 ref**
   - **位置**：`packaging/release_notes.py:8, 24`
   - **修改方案**：保留传入的原始 tag 字符串 `tag = sys.argv[1]`（例如 `v3.0.0`），将第 24 行的 `blob/master/docs/` 改为 `f"blob/{tag}/docs/"`（若未带 `v` 前缀则补齐或直接引用对应 tag），确保每次 GitHub Release 自动生成的文档链接精确指向该版本 tag 下的文件。

2. **[P2] 对齐 Windows `packaging/make_package.ps1` 与 Linux `packaging/make_package.sh` 的打包内容和后缀参数**
   - **位置**：`packaging/make_package.ps1:2-8, 28-32`
   - **修改方案**：
     1. 增加可选参数 `[string]$Suffix = $env:PAGANI_PACKAGE_SUFFIX`，非空时校验字符集并拼入 `$name = "PAGANI-Toolkit-$version-$Suffix-win64"`；
     2. 在拷贝 `docs` 后增加 `Copy-Item -Recurse docs\validation -Destination (Join-Path $docs "validation")`，避免离线包内 `VALIDATION_REPORT.md` 和 `USER_GUIDE.md` 的相对链接悬空。

3. **[P2] 更新中英文 `README` 的 3.0 特性摘要并清理过渡期措辞**
   - **位置**：`README.md:27-30`、`README_zh.md:27, 44-47`
   - **修改方案**：在 3.0 特性段落补入全局效率输出、大网络稀疏加权路径（`--sparse`）及十列 TSV 汇总导出；删除 `README_zh.md:27` 中“请配套使用支持输出标志 `e` 的 `CUBFW_Lp`”这句话（或改为说明 `--full` 通过 `e` 标志一次算出全局效率与 Lp）。

4. **[P2] 改善 Windows 长路径下的文件写入兼容性或报错可读性**
   - **位置**：`src/common/`（新增统一文件输出辅助或 `fs::u8path` 封装）及 `src/apps/CMakeLists.txt`
   - **修改方案**：短期可在写入失败抛 `Error("cannot write " + path)` 时，若 `_WIN32` 且 `path.size() >= 260`，附带提示 `(path length >= 260 characters; move the working directory to a shorter path or enable Windows long paths)`；中期可将 CLI/common 的 `std::ofstream` 路径参数统一通过 `std::filesystem::u8path`（C++17）构造，并为 Windows 可执行目标嵌入 `longPathAware` manifest。

5. **[P3] 补齐验证文档题头说明与 `benchmark_voxel_lp.py` 格式细节**
   - **位置**：`docs/VALIDATION_REPORT.md:3-6`、`docs/validation/realdata-full-2026-12-07.md:33`、`tests/realdata/benchmark_voxel_lp.py:238-243`
   - **修改方案**：在 `VALIDATION_REPORT.md` 开头明确第 1–5 节为 2.1/2.2 基准、第 6–7 节为 3.0 验证记录；将八被试 1% 无权汇总的匿名 TSV 纳入 `docs/validation/` 或注明对应生成方式；统一 `benchmark_voxel_lp.py` `__main__` 块的空格风格。
