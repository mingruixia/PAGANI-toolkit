## 审查日期

**日期**：2026-12-01  
**审查人**：自动每日审查（claude-opus-5-5）  
**项目**：PAGANI 脑网络分析工具包（C++/CUDA）  
**审查范围**：src/apps/、src/metrics/、src/gpu/、src/common/、tests/ 中近期修改文件

---

## 变更摘要

本次为首次自动审查，无历史基准可对比。根据文件修改时间（全部集中于 2026-11-20），本轮最大里程碑为 **M9：加权介数中心性 GPU 分发系统**，涉及以下新增/修改内容：

| 文件 | 类型 | 说明 |
|------|------|------|
| src/apps/bc_dispatch.cpp | 新增 | GPU/CPU 自动分发 + 校准缓存逻辑 |
| src/apps/bc_dispatch.hpp | 新增 | 分发接口声明 |
| src/apps/bc_atomic.hpp | 新增 | 原子文件替换工具（防并发写损坏） |
| src/apps/betweenness.cpp | 修改 | 集成 dispatch_weighted_bc，支持 --backend 参数 |
| src/metrics/weighted_betweenness.cpp | 新增 | CPU 加权 Brandes 实现（Dijkstra + log路径计数） |
| src/gpu/weighted_betweenness.cu | 新增 | GPU 加权 Brandes 核函数（逐源块并行） |
| src/gui/pipeline.cpp/hpp、mainwindow | 修改 | GUI 后端集成 |
| tests/weighted_bc_parity.py | 新增 | CPU/GPU 数值一致性测试 |
| tests/test_weighted_bc_dispatch.py | 新增 | 分发逻辑集成测试（校准/缓存/回退） |
| tests/test_gpu_scale.py | 新增 | 大规模分块/流式路径压力测试 |
| docs/M9_*.md、M9_REALDATA_SPEEDUP.svg | 新增 | 实测数据报告和加速比文档 |

构建产物（build-m9-portable/、build-m9-cuda/）均已更新，可移植包（无 CUDA 依赖）和 CUDA 包均已生成并打包。

---

## 代码质量问题

### 1. 硬编码硬件指纹（高风险）
**位置**：src/apps/bc_dispatch.cpp:108–112

```cpp
p.reference_gpu = batch == full_batch &&
    cpu.find("Threadripper 3970X") != std::string::npos && threads == 32 &&
    driver == "32.0.16.2114" &&
    std::string(prop.name) == "NVIDIA GeForce RTX 3080 Ti" &&
    g.n == 19574 && ...
```

这段代码将"M9 实测机器"的 CPU 型号、驱动版本、GPU 型号、节点数、边数范围全部硬编码为 GPU 优先条件。**问题**：
- 驱动更新或 OS 重装后驱动版本变化，会静默切换到 CPU，性能退化但无任何提示。
- 节点数精确匹配（g.n == 19574）使该逻辑对数据集高度敏感。
- 仅限 Windows（`#ifdef _WIN32`），但缺少说明为何 Linux 不需要此捷径。

**建议**：将 reference_gpu 条件迁移到外部配置文件或环境变量（如 PAGANI_BC_PREFER_GPU=1），或至少在启用时打印一条警告日志说明依据是硬编码档案而非实测。

---

### 2. 校准阈值为魔法数字（中风险）
**位置**：src/apps/bc_dispatch.cpp:177

```cpp
const std::string winner = cpu_s >= 1.10*gpu_s ? "gpu" : "cpu";
```

10% 的 GPU 优势门槛无注释，无命名常量。若将来需要调整（例如在内存带宽受限机器上），需要阅读代码才能找到。

**建议**：
```cpp
// GPU must be at least 10 % faster to justify switching (accounts for
// run-to-run noise and any overhead in auto mode).
constexpr double kGpuWinnerMargin = 1.10;
const std::string winner = cpu_s >= kGpuWinnerMargin * gpu_s ? "gpu" : "cpu";
```

---

### 3. delta 数组双重语义（中风险）
**位置**：src/gpu/weighted_betweenness.cu:68–69, 96, 148–164

```cu
// wide_rows 路径：先把 distance 快照写入 delta（第一次使用）
delta[v] = __longlong_as_double(distance[v]);
// ...
// 反向传播前清零，改作 dependency 数组（第二次使用）
if (wide_rows && lane == 0) delta[v] = 0.0;
```

同一个 GPU 缓冲区 `delta` 在前向阶段被用作"距离快照"，在后向阶段被用作"依赖值累积"。逻辑上正确（有 syncthreads 隔开），但命名使两种用途混淆，增加核函数阅读难度。

**建议**：用注释明确两阶段：
```cu
// Phase 1 (wide_rows only): delta[] reused as distance snapshot for coalesced reads.
// Zeroed before Phase 2.
// Phase 2: delta[] accumulates per-node dependency (Brandes delta).
```
或将快照写入单独的共享内存/寄存器变量，改名为 `snap`。

---

### 4. 误导性错误信息（中风险）
**位置**：src/metrics/weighted_betweenness.cpp:72–73

```cpp
if (log_paths[node] == -infinity)
    throw Error("weighted betweenness: edge lengths exceed the precision of the shortest-path distances");
```

该条件实际上在说：一个出现在 BFS 顺序中的节点，其 log_paths 仍为 -∞，意味着它从未被任何最短路径前驱更新过。这通常是数值精度问题（shortest_arc 判断过于严格），而非"边长超出精度"。错误信息可能误导用户去检查边权量级，而真正的问题是 kWeightedBetweennessRelativeTolerance 是否适合该图。GPU 版本（weighted_betweenness.cu:221）使用相同措辞，两处一致但均不准确。

**建议**：改为：
```
"weighted betweenness: a reachable node has no counted shortest path — "
"edge weights may be too close to zero or the relative tolerance too tight"
```

---

### 5. 隔离节点桶化系数未注释（低风险）
**位置**：src/apps/bc_dispatch.cpp:119

```cpp
key << ... << (20ull * isolates / g.n) << ...
```

乘以 20 将隔离节点占比分成 20 个桶（每桶 5%），用于缓存键中的"近似隔离率"。意图正确（避免因精确计数变化导致缓存失效），但无任何注释。

**建议**：加注释：
```cpp
// Bucket isolated-node fraction in 5 % steps so minor count changes reuse the cache.
key << ... << (20ull * isolates / g.n) << ...
```

---

### 6. CPU-only 包工具名称与功能不符（低风险）
**位置**：src/apps/betweenness.cpp:20

```cpp
constexpr const char* name = "CUBC";   // CPU backend path
```

"CUBC" 名称暗示 CUDA，但在 `PAGANI_CPU_BACKEND` 编译路径下这是纯 CPU 工具。用户查看日志时会看到 "CUBC" banner，可能产生困惑。这是历史遗留问题，改动有向后兼容风险，但至少应在注释中说明。

---

### 7. --threads 0 与 PAGANI_THREADS 的交互未文档化（低风险）
**位置**：src/apps/betweenness.cpp:40

```cpp
if (n == 0 && !std::getenv("PAGANI_THREADS")) n = std::min(32u, hardware_threads());
```

当用户传入 `--threads 0` 且未设置 `PAGANI_THREADS` 环境变量时，程序静默使用 min(32, 硬件线程数)。若 `PAGANI_THREADS` 已设置，则 --threads 0 被忽略。这一行为在工具使用说明（UsageError 信息）中没有体现。

**建议**：在用法字符串中补充：`[--threads N]  (0 = hardware default, capped at 32)`。

---

## 进展评估

这是首次自动审查，无法与前次对比。从代码状态判断：

- **M9 功能已完整交付**：GPU 加权介数中心性核函数、CPU 回退、自动校准/缓存分发、GUI 集成均已实现，测试覆盖校准流程、缓存复用、GPU 强制模式、负权重拒绝、temp 文件清理等场景。
- **文档齐全**：M9_WEIGHTED_BETWEENNESS_GPU.md、M9_REALDATA_BACKEND.md、M9_REALDATA_SPEEDUP.svg 均已生成。
- **构建产物已更新**：portable 包（无 CUDA）和 cuda 包均已重建。
- **待确认**：git log 未返回提交历史（可能仓库无提交或命令未成功），无法确认提交粒度和 PR 状态。建议手动确认 git 状态。

整体评估：**M9 里程碑开发完成，处于待集成/待审阅阶段**。

---

## 改进建议（优先级排序）

### P1 — 应尽快处理

**[P1-1] 移除或外化硬编码硬件指纹**  
**位置**：src/apps/bc_dispatch.cpp:107–113  
当前逻辑将特定机器的 CPU/GPU/驱动版本硬编码为 GPU 优先条件，驱动升级后静默回退 CPU 且无日志说明。  
**修改方案**：将 reference_gpu 逻辑替换为检查环境变量 `PAGANI_BC_FORCE_GPU`，并在现有机器上运行一次 calibrate 生成缓存，彻底废弃指纹匹配。旧代码可以 `#if 0` 注释保留作为参考。

---

### P2 — 建议在下个迭代处理

**[P2-1] 为校准门槛定义命名常量**  
**位置**：src/apps/bc_dispatch.cpp:177  
将 `1.10` 提取为 `kGpuWinnerMargin` 并加注释说明含义（见上文）。

**[P2-2] 修正 delta 双重语义的注释**  
**位置**：src/gpu/weighted_betweenness.cu:67–70, 96  
在两个使用阶段前各加一行注释，明确当前阶段语义（距离快照 vs 依赖累积）。

**[P2-3] 修正 log_paths 错误信息**  
**位置**：src/metrics/weighted_betweenness.cpp:73 和 src/gpu/weighted_betweenness.cu:221  
改为更准确的错误描述（见上文建议）。

---

### P3 — 长期维护建议

**[P3-1] 为隔离节点桶化系数加注释**  
**位置**：src/apps/bc_dispatch.cpp:119  

**[P3-2] 补充 --threads 0 行为的用法说明**  
**位置**：src/apps/betweenness.cpp:29（UsageError 字符串）  

**[P3-3] 在 CPU backend 的 "CUBC" banner 旁加注释**  
**位置**：src/apps/betweenness.cpp:20  
说明此处保留 "CUBC" 名称是为向后兼容，非 GPU 功能。

---

*审查结束。共发现 7 项质量问题，1 项高风险（硬编码硬件指纹）、2 项中风险、4 项低风险。无阻断性 bug，代码整体质量良好。*

## PAGANI 维护处理记录（2026-12-01）

| 审查项 | 处理与依据 |
|---|---|
| 1 自动后端与硬件档案 | 核实源码和 M9 实测记录。Auto 原已输出选择原因，优先使用本机校准；保留有实测依据的 Windows 加速范围。更新 bc_dispatch.cpp 日志，区分内置 Windows 基准和本机校准，未匹配时提示使用 --backend calibrate。已有 --backend gpu 可显式选择 GPU。 |
| 2、5 校准门槛和缓存键 | 在 bc_dispatch.cpp 为 1.10 倍耗时比命名，注明孤立节点占比按 5 个百分点分档。 |
| 3 GPU 缓冲区 | 在 weighted_betweenness.cu 标明距离快照的使用和清零后累积依赖值的阶段。 |
| 4 数值错误提示 | CPU、GPU 均明确指出可达节点没有计入任何最短路径，并提示检查边长跨度造成的距离舍入。同步更新既有极端权重用例的预期消息。 |
| 6、7 程序名和线程设置 | 在 betweenness.cpp 说明旧脚本依赖 CUBC 名称，更新加权工具用法，说明显式 --threads 0 优先沿用 PAGANI_THREADS，未设置时最多使用 32 个硬件线程。 |

本机 Windows 增量编译通过。对重新编译的程序运行 test_weighted_bc_dispatch.py（2/2 通过）和 weighted_bc_parity 配对的 test_weighted_betweenness.py（18/18 通过）。覆盖校准和缓存、设备不可用时的回退，以及等长路径、断连网络和极端权重的 CPU/GPU 对照。逐例结果在 build-v3-rc1-win/bc-review-parity.json。本轮未修改算法定义和候选发布归档。首次处理落实 6 项；第 1 项当时仅补充日志，后续处理见下。

### 当日复核与最终结果

第 1 项已补齐。开发版删除了按固定 CPU、GPU、驱动及图规模优先选择 GPU 的代码。Auto 命中本机校准时采用其结果，未命中时使用 CPU 并提示校准。手动指定继续使用已有的 --backend gpu。使用手册和现有分发测试已同步更新。

本机重编后，后端测试 2/2 通过。对历史真实被试的 0.50% 网络（19,574 节点、957,805 条无向边）以 32 线程校准：CPU 17.5934 秒、GPU 17.4951 秒，耗时比低于 1.10，保存 CPU。Auto 随后读回该记录，两次输出均与历史 CPU 节点结果逐字节一致。系统默认缓存路径在本次执行中拒绝写入，验证时将 PAGANI_BC_CACHE_DIR 指向 build-v3-rc1-win/bc-local-cache。运行日志位于 build-v3-rc1-win/bc-calibration-21374b5d0697492fb76f43e817f20cb2/。全部 7 条已在本地开发版落实；已有候选发布包未重新打包。
