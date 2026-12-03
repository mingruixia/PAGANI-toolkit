## 审查日期
2026-12-03（周四，Asia/Shanghai），每日定时审查。

说明：review_daily_2026-12-01.md 的文件名取自 UTC 日期，实际在 2026-12-02 07:00（本地时间）的定时运行中写入，本报告按本地日期命名。更重要的是：该文件在 git 中有一版 228 行的完整报告（提交 7703b28，2026-12-01 09:20），含 7 项代码质量问题与 P1/P2/P3 建议；12-02 的运行把它覆盖成了短版，工作区相对已提交版本为 19 行新增、217 行删除（`git diff --stat`）。工作区这份短版另附有「2026-12-02 处理记录」，所以我没有直接还原。完整版可用 `git show HEAD:review/review_daily_2026-12-01.md` 取回；HEAD（`592f730`）中该文件仍是 `7703b28` 提交的完整版，`592f730` 本身没有改动 `review/`，历史没有丢。下文「昨日建议的处理结果」只针对短版，完整版的 7 项问题尚未逐项核对。

## 变更摘要
范围：上次审查（2026-12-02 07:00）至今。本次为静态审查，没有重新编译，也没有运行测试。

**昨日建议的处理结果**（见上一份报告末尾的「2026-12-02 处理记录」）
- 常量时间序列：只更新了 `docs/USER_GUIDE.md` 的排障说明，没有改代码，也没有加预检。
- 重复 TSV：核查后保留，`packaging/` 内没有 TSV，`dist/` 内的表各对应不同验收。
- 硬编码路径：汇总脚本未发现硬编码的数据路径。

**晚于上次审查的修改**（按文件修改时间，本地时间）
- 07:47 `tests/_work/linux-full-example/exefiles/CUBFW_Lp`：为本机 GPU 重新编译的无权版本，属开发测试程序（目录被 git 忽略）。
- 07:48 `packaging/linux/example_pipeline.sh`：支持 `--full`（路径标志 genl，并运行 LocalEfficiency 与 Assortativity），只接受 0 个或 2 个位置参数。
- 07:48–07:50 `README_zh.md`、`docs/USER_GUIDE.md`。
- 07:49–07:50 `dist/linux-full-example-20261202/`：quick.tsv、full.tsv、两份日志和本机验收.md。
- 08:39 `tests/realdata/benchmark_voxel_lp.py`（10126 字节）。
- 08:39 `tests/.pytest_cache` 更新，`lastfailed` 只有 2 字节，推测没有失败用例，未复跑确认。
- 提交 `592f730`（2026-12-02 08:40）：Add sparse weighted paths and cross-platform network summaries，把上述稀疏加权 Lp、汇总导出等改动提交入库；此外工作区仅 `review/review_daily_2026-12-01.md` 有未提交修改（即上述覆盖）。
- `src/` 没有新的修改：最近一批 C++/CUDA 改动（GUI 流水线、稀疏加权 Lp 等）都在 2026-12-01 23:04 及更早。

**文档覆盖核对**
- `docs/USER_GUIDE.md`：`--full` 1 处，`export_summary` 1 处；`README_zh.md`：`--full` 2 处，`export_summary` 1 处（-1 表示读取失败）。

**Git 记录**
```
592f730 Add sparse weighted paths and cross-platform network summaries
7703b28 Integrate mixing metrics and local efficiency in Qt and calibrate weighted BC locally
17d07f9 Avoid Windows import library collisions in parallel builds
1c6298c Add local efficiency and CPU/CUDA weighted betweenness
6c26bb8 Version 2.3.0
3670eea Linux package of the command-line tools (including the GPU tools)
b286146 Read gzip-compressed images (.nii.gz)
9e28dde docs: development plan for 2.3 (.nii.gz, Linux) and 3.0 (new metrics)
5b71b83 GPU tools: build machine code for Volta (sm_70) and A100 (sm_80)
b1d1273 Validation report: 2.2.0 vs 2.1.0 on the GPU and real data
--- status ---
 M review/review_daily_2026-12-01.md
--- diff stat ---
 review/review_daily_2026-12-01.md | 236 +++-----------------------------------
 1 file changed, 19 insertions(+), 217 deletions(-)
```

## 代码质量问题
按文件列出，位置用函数名或段落名。

### `packaging/linux/export_summary.py`
- `export()`：临时文件由 `NamedTemporaryFile` 创建，权限是 0600，`os.replace` 之后目标 TSV 也是 0600。共享服务器上同组用户读不到，这和 Windows 端的行为不同。
- `export()` 用 `p.name.encode` 的 utf-16-be 结果作排序键，是为了与 Qt 的排序一致，代码里没有注释说明。
- 其余部分清晰：CSR 头校验、逐项错误信息、原子替换、Python 3.6 兼容写法都没有问题。

### `tests/test_summary_export.py`
- `test_cli_and_atomic_replacement` 一个方法串联三个场景，失败时难以定位。
- 加权模式只有失败路径（缺少权重段的 CSR），没有成功路径；也没有覆盖：目录不存在、目录内无 .csr、输出后缀不是 .tsv、输出文件权限。

### `packaging/linux/example_pipeline.sh`
- 只有 `set -e`，缺 `-u` 和 `pipefail`。
- `CUCorMat` 那一行的位置参数（0.2 n n s 5 10）没有注释说明含义。
- 汇总表写进输入目录 `$D`，与 BOLD 数据混放，重复运行时输入目录会越来越乱。
- 只覆盖无权网络；没有检查 `exefiles/` 与 `python3` 是否存在，缺失时报错来自后面的某一步，不直观。

### `packaging/make_package.sh`
- 版本号由 `sed` 从 `project(... VERSION x.y.z)` 取数字，CMake 的 VERSION 只能写数字，rc 标识若没有另行传入，包名无法区分 rc 与正式版。
- `tar` 没有固定排序和修改时间，同一输入重复打包得到的 tar.gz 不可比对。
- 构建目录不存在或 `package/` 不完整时，`cp -r` 的报错不指明原因。

### `tests/realdata/benchmark_voxel_lp.py`
- `benchmark()` 用 `assert` 做数据校验（图对称、节点数、权重为正、度数范围）。`python -O` 会跳过这些检查，且失败时只有裸 AssertionError。
- 用 `re.search(...).groups()` 读取 `batch=... device_buffer_bytes=...`，日志格式不符（例如走了其他路径或程序版本不同）时抛 AttributeError，看不出原因。
- `max(samples)`：`nvidia-smi -lms 500` 的采样为空时抛 ValueError。
- `results.json` 只在全部校验通过后才写；建图和稀疏 Lp 可能运行很久，中途失败时已经算出的耗时与图统计全部丢失。
- `flat = volume.ravel(...)` 要求返回的是视图，后续 `flat[indices] = ...` 才会写进 `volume`。当前数组是 F 连续所以成立，但这个依赖没有任何检查。
- 可执行文件名写死 `.exe`（`CUCorMatHr.exe`、`CUBFW_Lp.exe`、`BFS_MulCPU.exe`），docstring 也写明是 Windows 示例；Linux 包里没有 .exe，脚本不能直接用于 Linux 包。
- `compare_cpu` 的 CPU 线程数默认写死为 32，命令行无法调整。
- `Lp` 与 `1/eg` 的比较容差是 5e-6，而 `_Lp.txt` 只有 6 位有效数字，最坏舍入误差正好是 5e-6，没有余量。
- `benchmark()` 约百行，建图、图统计、GPU 监控、逐节点校验混在一起；后半段（`samples=`、`values=` 这些赋值）没有空格，与前半段风格不一致。

### `src/gpu/weighted_efficiency.cu`
- 魔法数字没有命名：`count >= 64`（切换 pull 的最小前沿）、`rows[n] / 20`（弧数阈值）、`nnz / n >= 32`（wide 判定）、`multiprocessors * 4`（批大小）、`free_device_memory() / 2`（显存占用上限）。
- `relax_dense` 每轮都对全部 n 个顶点复制一次 snapshot，代价是 O(n × 轮数 × 源数)。当前只在平均度 ≥ 32 的图上使用，轮数很少，问题不大；以后放宽 wide 条件，高直径图会明显变慢。
- `efficiency_weighted_sparse` 约九十行，参数校验、对称性检查与 `min_in` 构造、批大小规划、核函数启动、结果归约都在一个函数里。
- `sums` 在校验权重是否存在之前就分配；不影响结果，但顺序可以调整。
- 在本次读取的文件里没有看到稀疏路径与稠密路径在小图上逐节点对拍的用例（`tests/test_graph_metrics.py` 本次未读取，需确认）。

### `src/apps/lp_main.hpp`
- flags 含 e 的分支里新定义的 `path` 遮蔽了外层同名的 `path`（网络文件路径），后续改动容易用错。
- 文件头注释的 Outputs 一行没有列出新增的 `_global_efficiency.txt`。
- lambda 的参数 `argc`、`argv` 遮蔽外层函数同名参数（-Wshadow 会报）。

### 仓库与文档
- `.gitignore` 里 `/dist/` 与 `dist/` 重复。
- `dist/` 被 git 忽略，里面的验收记录（本机验收.md、TSV、日志）没有版本管理，只存在于这台机器上。
- `CHANGELOG.md` 的 Unreleased 段只有 `e` 标志与 `--sparse` 两条，缺 Linux 十列汇总导出、`example_pipeline.sh --full`、打包新增 `export_summary.py`。

## 进展评估
- 方向：Linux 命令行包与十列汇总导出处于验收收尾阶段。quick 与 full 两种模式在本机 WSL 上完成验收，四行十列全部填入，独立复算的最大绝对误差：全局效率 1.95e-16 以内、平均局部效率 4.00e-7 以内（受六位有效数字格式化影响）、同配系数 4.45e-16 以内。
- 昨日三项建议均已有结论，但常量时间序列一项只做了文档说明，代码层面没有预检。
- 核心代码本期没有变化。稀疏加权 Lp 的 GPU 路径和基准脚本都在，但本期没有新的基准结果文件，`benchmark_voxel_lp.py` 的 08:39 修改是否已重跑未见记录。
- 风险：full 验收用的是开发测试版 `CUBFW_Lp` 加 rc.1 包里的其他程序，不是同一个干净发布包；full 模式只在 2 名合成被试、每图 56 个节点上验证，没有真实数据规模的对照；只在一台 WSL 机器上跑过。
- 距离正式发布还差：CHANGELOG 补全、可区分 rc 的包名、用干净发布包重跑 quick 与 full 验收。

## 改进建议（优先级排序）

**P1（发布前应完成）**
0. 先处理报告被覆盖的问题：二选一——(a) `git checkout -- review/review_daily_2026-12-01.md` 还原完整版，把 12-02 处理记录单独存为 `review/handling_2026-12-02.md`；(b) 保留现状，但把完整版另存为 `review/review_daily_2026-12-01_full.md` 再提交。之后逐项核对完整版的 7 项问题（`bc_dispatch.cpp` 硬件指纹硬编码、校准阈值魔法数字、delta 数组双重语义、误导性错误信息等）是否已处理，并并入后续审查的对比基准。
0b. 修改每日审查任务的流程：写报告前先检查目标文件是否已存在，已存在则追加或使用带序号的新文件名，不得覆盖；处理记录不要追加进审查报告。
1. 补全 `CHANGELOG.md` 的 Unreleased 段：增加 Linux 包新增 `export_summary.py` 与十列汇总导出、`example_pipeline.sh --full`（附带 LocalEfficiency、Assortativity）、`packaging/make_package.sh` 打包内容变化。
2. 让包名区分预发布版本：`make_package.sh` 接受第三个参数或环境变量 `PAGANI_PACKAGE_SUFFIX`（例如 rc.2），拼进 `name`；`tar` 增加 `--sort=name --mtime=@0 --owner=0 --group=0`，使打包可复现。发布前用干净的 rc 包（不混用开发测试程序）重跑 quick 与 full 验收，并把结论写进 `docs/VALIDATION_REPORT.md`。
3. `export_summary.py` 的 `export()` 在 `os.replace` 之前补上权限，让输出文件遵循 umask：
```
mask = os.umask(0); os.umask(mask)
os.chmod(temporary.name, 0o666 & ~mask)
```
Windows 上 `os.chmod` 影响有限，不需要分支。

**P2（近期完成）**
4. `tests/realdata/benchmark_voxel_lp.py`：
   - 把 `assert` 校验改成 `raise ValueError(...)`，信息里带上实际值（节点数、度数均值、权重范围）。
   - 解析日志的 `re.search` 先判空，没有匹配时抛出带日志路径的错误；`samples` 为空时同样给出明确错误。
   - 建图完成后、稀疏 Lp 之前先写一次 `results.json`（含 construction_s 与图统计），最后再覆盖写全量。
   - 构造 `flat` 后用 `np.shares_memory(flat, volume)` 校验视图关系，不成立时抛错。
   - 增加 `--cpu-threads` 参数；可执行文件后缀按平台选择（Windows 用 .exe，其他平台为空）。
   - `Lp` 与 `1/eg` 的容差改为 1e-5，或直接比较格式化后的值。
   - 把 `benchmark()` 拆成 `graph_stats()`、`run_sparse_lp()`、`check_nodes()`，并统一格式（可用 black 或 ruff format）。
5. `tests/test_summary_export.py`：拆成多个测试方法；增加加权成功路径（构造带权重段的最小 CSR，偏移参照 `dimensions()`）、目录不存在、无 .csr、输出后缀错误、输出权限。
6. `packaging/linux/example_pipeline.sh`：改成 `set -euo pipefail`；给 `CUCorMat` 那一行加注释说明各位置参数；汇总表改写到单独的输出目录，或用可选参数指定；脚本开头检查 `exefiles/` 与 `python3`；补一个加权网络的示例分支，或在文件头写明只覆盖无权网络。
7. `src/gpu/weighted_efficiency.cu`：把魔法数字提取为命名常量并注明来源（实测或经验）；从 `efficiency_weighted_sparse` 中拆出 `build_min_incoming()` 与 `plan_batch()`；确认或补充稀疏与稠密路径在小图（含非对称权重、孤立点、非连通图）上的逐节点对拍测试。

**P3（有空再做）**
8. `src/apps/lp_main.hpp`：把 e 分支里的 `path` 改名为 `out_path`；文件头 Outputs 补上 `_global_efficiency.txt`；lambda 参数改名；`export_summary.py` 的排序键加一行注释。
9. `.gitignore` 删掉重复的 `dist/`；决定验收记录的归宿：要保留的（例如 `本机验收.md` 与基准 TSV）移到 `docs/validation/` 并入库，`dist/` 只放构建产物。
10. 报告文件名和「审查日期」一律用本地日期（Asia/Shanghai），不要用 UTC。上一份报告的文件名偏差一天，是否改名由你决定。
