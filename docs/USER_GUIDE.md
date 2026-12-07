# PAGANI Toolkit — User Guide

PAGANI (**PA**rallel **G**raph-theoretical **AN**alysIs) Toolkit builds
voxel-wise functional brain networks from resting-state fMRI and computes their
graph-theoretical metrics, using the GPU for the expensive steps. For the
methods and benchmarks see the PAGANI paper (Human Brain Mapping, 2018;
`docs/PAGANI_manuscript_revised.pdf` in the package).

Contents: [1 Installation](#1-installation) · [2 Preparing data](#2-preparing-data) ·
[3 Using the GUI](#3-using-the-gui) · [4 Command-line tools](#4-command-line-tools) ·
[5 Output files](#5-output-files) · [6 Memory and run time](#6-memory-and-run-time) ·
[7 Environment variables](#7-environment-variables) · [8 Troubleshooting](#8-troubleshooting)

---

## 1. Installation

Requirements

- Windows 10/11, 64-bit, or x86-64 Linux with glibc 2.28 or newer (command-line
  tools only)
- An NVIDIA GPU of the Pascal generation (GeForce GTX 10xx) or newer, i.e.
  compute capability 6.1 or higher (Tesla P100, 6.0, is not supported), with a
  current driver (CUDA 12 compatible: 527.41 or later on Windows, 525.60.13 or
  later on Linux). Only network
  construction, Lp (`CUBFW_Lp`), betweenness, eigenvector centrality and the
  Newman modularity tool use the GPU; every other tool runs on the CPU.
- Enough host memory for the networks you build (see section 6).

**Linux** (command-line tools only): unpack
`PAGANI-Toolkit-<version>-linux-x64.tar.gz` (`tar xzf …`). It needs x86-64
Linux with glibc 2.28 or newer (RHEL/Rocky/Alma 8, Ubuntu 20.04, Debian 11 and
newer) and an NVIDIA driver ≥ 525.60.13; no CUDA toolkit. The tools have the
same names (without `.exe`), arguments and outputs as on Windows, in the same
`exefiles/` and `exefiles_weighted/` folders; `example_pipeline.sh` is a
complete example analysis. Run it with the BOLD directory and mask:

```sh
bash /opt/PAGANI/example_pipeline.sh /data/study/bold /data/study/grey.nii.gz
```

After all tools succeed, the script uses Python 3.6+ to write
`unweighted-summary.tsv` in the BOLD directory. Each network contributes
one row. The default computes Lp and Cp and includes any other metric files
already present. To compute all ten summary fields, use:

```sh
bash /opt/PAGANI/example_pipeline.sh --full /data/study/bold /data/study/grey.nii.gz
```

Full mode uses the same shortest-path run for Lp and global efficiency
(`CUBFW_Lp` must support the `e` flag). It also computes observed mean local
efficiency and degree assortativity. In either mode, pass
`--summary /data/results/summary.tsv` before the BOLD directory and mask to
write the table to another existing directory.
With no arguments, the script uses the example paths shown above.

Use `CUDA_VISIBLE_DEVICES` or `PAGANI_GPU` to choose
the GPU on multi-GPU nodes.

**Windows**: unzip `PAGANI-Toolkit-<version>-win64.zip` anywhere (no installation, no CUDA
toolkit needed) and start `PAGANI.exe`. The folder layout must be kept:

```
PAGANI.exe                 GUI
exefiles\                  tools for unweighted (binary) networks
exefiles_weighted\         tools for weighted networks
docs\                      this guide, the validation guide, the paper
```

## 2. Preparing data

- **One preprocessed 4D NIfTI-1 image per subject** (`.nii` or gzip-compressed
  `.nii.gz`), all in one folder — the *working directory*. Typical preprocessing:
  slice timing, realignment, normalisation to a template, nuisance regression,
  band-pass filtering. All images must have the same dimensions and number of
  time points ≥ 3. Every `.nii` and `.nii.gz` file in the working directory is
  treated as a subject, except the mask file; the subject name is the file name
  without `.nii`/`.nii.gz`, so `sub01.nii` and `sub01.nii.gz` give the same
  output names (both in one folder is an error). Compressed images are
  decompressed while they are read, without temporary files.
- Outputs of fMRIPrep (`desc-preproc_bold`) are not yet denoised: apply nuisance
  regression and band-pass filtering first (e.g. XCP-D, whose
  `desc-denoised_bold.nii.gz` files can be used directly).
- **A mask** (`.nii` or `.nii.gz`) with the same x/y/z dimensions, e.g. a grey-matter probability map
  resampled to the functional resolution. Voxels whose mask value is greater
  than or equal to the *mask threshold* are the network nodes (for a binary
  mask use a threshold such as 0.5).
- Supported data types: uint8, int8, int16, uint16, int32, uint32, float32,
  float64, either byte order; `scl_slope/scl_inter` scaling and header
  extensions are handled.
- The number of nodes grows quickly with resolution: a grey-matter mask has
  roughly 10–20 thousand voxels at 4 mm, 25–50 thousand at 3 mm and
  90–150 thousand at 2 mm, depending on the mask threshold. Large networks need
  sparse thresholds and, at the highest resolutions, the high-resolution
  construction (section 6).
- Time series must not contain NaN or Inf inside the mask.

Voxels with a constant time series inside the mask get zero correlations; the
construction tools report how many there are.

## 3. Using the GUI

The window has four groups of settings on the left and the log on the right.

**Data** — working directory, mask file, mask threshold and network type
(unweighted or weighted). The network type selects `exefiles` or
`exefiles_weighted` for every step.

**Network Construction** (uncheck the group to analyse networks built earlier;
they are read from `<working directory>\unweighted` or `\weighted`)

- *Standard* (`CUCorMat`): individual networks; optionally a group-level
  network (average of the correlation matrices, either of r or of Fisher z) and
  the whole correlation matrix (`.cormat`).
- *High resolution* (`CUCorMatHr`): never keeps the whole correlation matrix in
  memory, for very large networks; individual Pearson networks only.
- *Threshold*: correlation (edges with r > t; values in (−1, 1)) or sparsity
  (percentage of all node pairs that become edges; values in (0, 100]). Several
  values separated by spaces build one network per value.

**Global Metrics** — characteristic path length Lp, clustering coefficient Cp
(Onnela or Barrat for weighted networks), gamma, lambda, small-world sigma,
modularity (Louvain, Newman on GPU, Newman on CPU), assortativity, the
rich-club coefficient and mean local efficiency.

Select **Assortativity** for degree assortativity on unweighted networks or
strength assortativity on weighted networks. **Rich-club coefficient** shows
its membership rule for the selected network type. Unweighted clubs use
degree > k, and weighted clubs use degree ≥ k. Leave **Max k** blank to
use each network's largest degree, or enter a positive 32-bit integer.

**Random networks** is shared with the other random-network metrics and accepts
0–100,000. For rich club alone, 0 or blank produces the observed curve only.
A positive count adds the random mean and normalized curve. Gamma, lambda
and sigma require a positive count. On existing CSR networks, either of the
two new global metrics can run without a mask. Exported scripts retain
the selected metrics, network type, random count and Max k.

**Nodal Metrics** — nodal efficiency, nodal clustering coefficient, degree
(strength for weighted networks), betweenness (weighted or unweighted), eigenvector
centrality and participation coefficient. Nodal metrics are written as `.nm`
files and converted to NIfTI images with the mask.

For local efficiency, select **Mean local efficiency** in **Global Metrics**
to write `_leff.txt`, **Local efficiency** in **Nodal Metrics** to write
`_leff.nm` and `_leff.nii`, or **Normalize local efficiency to random networks**
to write `_leff_norm.txt`. The three selections are independent. Normalization
divides the observed global mean by the mean over the random networks.
Set the shared **Random networks** field to 1–100,000 to enable this comparison.
When the mean and normalization are both selected, the text file also stores
the means of the individual random networks. In weighted mode,
**Scale local efficiency weights by maximum** opts into division by the
network's largest weight. The default retains the original weights.
Saved scripts retain these choices and the random-network count.

Options that need other results are enabled automatically (e.g. sigma enables
gamma and lambda, participation enables modularity); hovering over an option
shows what it computes and which files it writes.

**Run** checks the settings and runs the steps one after another in the
background; the log shows the output of every program and the progress bar the
current step. **Stop** terminates the running step. If a step fails, the run
stops and the reason is shown.

**Save Script…** writes the steps as a Windows batch file that can be run on
another computer or later from a command prompt (all paths are quoted; the
script stops at the first error). **Load Script…** restores all settings from a
saved script; scripts of PAGANI 1.x/2.0 can also be loaded.

Select **Use relative paths** beside **Save Script** to create a portable batch
file. Save it on the same drive or network share as the toolkit, working folder
and mask. Copy these together and preserve their relative layout. You can run
the batch from any working directory or load it in the moved toolkit. With the
option off, the GUI exports the usual absolute paths.

### Export a network summary

Select the working directory and **Network type**, then click **Export summary (TSV)**
beside **Run**. Each CSR file in the selected `weighted` or `unweighted` subfolder
contributes one row with its filename, node count, global efficiency and Lp,
followed by `undirected_edges`, `density_pct` (0–100) and `mean_degree`.
These counts assume a simple undirected graph with both directions stored, as
produced by PAGANI. With N nodes and E undirected edges, density is
100 × 2E/[N(N−1)] and mean degree is 2E/N, including isolated nodes.
A single node has density zero. Weights do not affect these three columns.
Only CSR dimensions are read. Imported graphs must already be symmetric;
an odd entry count or one exceeding N(N−1) leaves the three cells blank.
The table uses UTF-8 and preserves the numeric text from the result files.
The final three columns are `Cp` (mean clustering coefficient, `_cp.txt`),
`mean_local_efficiency` (observed mean, `_leff.txt`) and `assortativity`
(`_assort.txt`; degree for unweighted graphs and strength for weighted graphs).
Lp, Cp and mean local efficiency use the first line, which describes the observed
network. Later random-network values and the separate normalized local efficiency
file are excluded. A recorded `nan` is preserved as an undefined result. A missing metric file
leaves a blank cell; an invalid header or unreadable result is reported before
the destination is replaced. Export reads existing results without running metrics.

On Linux, the package includes the same ten-column export as a standalone
Python 3.6+ command (standard library only). Pass the working directory, select
the network type explicitly, and provide the output filename. For example:

```sh
python3 /opt/PAGANI/export_summary.py /data/study --type weighted /data/study/weighted-summary.tsv
```

Use `--type unweighted` for the other subfolder. Each invocation summarizes
all networks in the selected subfolder. A successful export replaces the
specified TSV. A failed export returns a nonzero status and preserves the prior table.

### Repeat a Windows GUI release check

1. Copy a small 4D BOLD image to an empty working folder and select its aligned mask.
   Select **Unweighted**, standard Pearson construction and one sparsity, for example 5%.
2. Select **Lp**, **Global efficiency**, **Mean local efficiency** and nodal
   **Local efficiency**. Save the script outside the output subfolder. Change the
   selections, load the script and confirm that the network type, threshold and metrics return.
3. Click **Run** and export the summary. Keep the TSV and move the generated
   `unweighted` folder aside. Run the saved batch file with the same inputs.
4. Export a second TSV. Both runs should give the same network names, topology,
   global efficiency, Lp and mean local efficiency. Compare the two sets of
   `_leff.nm` and `_leff.nii` files as well. Columns for unselected metrics stay
   blank. Record the package version and any difference. Repeat with **Weighted**
   when checking a change to that mode. [Eight-subject check](M11_RELEASE_REALDATA_VALIDATION.md)

### Interpreting magnitudes across node definitions

At 1% density the eight 4 mm unweighted voxel networks in our validation set
had 19,574 nodes each, Lp 3.05–4.55 and Cp 0.331–0.377. The corresponding
global efficiencies were approximately 0.220–0.328 (reciprocals of the
reported harmonic Lp). For one of these subjects we also averaged the same
voxel time series within spatial blocks before building a second graph.

| Nodes at 1% density, same subject | Global efficiency | Lp | Cp | Small-world sigma |
|---|---:|---:|---:|---:|
| 19,574 individual voxels | 0.29335 | 3.40895 | 0.33727 | 2.99216 |
| 343 spatial regions (5 × 5 × 5 voxel blocks intersecting the mask) | 0.04240 | 23.5874 | 0.24844 | 2.04029 |

At this density the voxel graph has about 196 neighbours per node and the
region graph about 3.4. Averaging time series also changes correlations and the
retained edges. Interpret these examples with their mask, density, node
definition and random-network settings. They illustrate one processing pipeline
and do not establish population limits or an expected ordering for atlas-based
networks. [Data and calculation details](validation/realdata-full-2026-12-07.md)

## 4. Command-line tools

All tools print their usage when started without arguments, return 0 on
success and a non-zero code on failure. The tools in `exefiles` read unweighted
networks (`*.csr`), those in `exefiles_weighted` weighted networks
(`*_weighted.csr`). A tool that takes a directory processes every network file
in it.

### 4.1 Network construction

```
CUCorMat.exe  BOLD_dir mask.nii mask_threshold to_average to_save_cormat threshold_type thresholds...
```

| argument | values |
|---|---|
| `to_average` | `n` individual networks · `yn`/`yf` group network only (average of r / of Fisher z) · `bn`/`bf` individual and group networks |
| `to_save_cormat` | `y` also writes the correlation matrix (`<subject>_<N>.cormat`, group: `ave_<subjects>_<N>.cormat`) · `n` |
| `threshold_type` | `r` correlation (edges with r > t) · `s` sparsity in % |

Example: `exefiles\CUCorMat.exe D:\study\bold D:\study\grey.nii 0.2 bn n s 1 5 10`

```
CUCorMatHr.exe  BOLD_dir mask.nii mask_threshold n threshold_type coefficient thresholds...
```

`coefficient`: `p` Pearson, `s` Spearman, `ps` both. Networks are named
`<subject>_<N>_pearson_…` / `_spearman_…`.

```
exefiles_weighted\CuCorMat-sca-kendall.exe  BOLD_dir mask.nii mask_threshold n threshold_type thresholds...
```

Kendall's tau-b networks (weighted), written to `BOLD_dir\weightedKendall`.

Networks are written to `BOLD_dir\unweighted` (tools in `exefiles`) or
`BOLD_dir\weighted` (tools in `exefiles_weighted`) as

```
<subject>_<N>_spa<sparsity>%_cor<r>.csr            unweighted
<subject>_<N>_spa<sparsity>%_cor<r>_weighted.csr   weighted
ave_<subjects>_<N>_spa…                            group network
```

`N` is the number of nodes, `spa` the sparsity (the requested value for
sparsity thresholds, the resulting value for correlation thresholds) and `cor`
the correlation threshold (the requested value, or the weakest edge's r for
sparsity thresholds).

### 4.2 Network metrics

| tool | arguments | outputs per network |
|---|---|---|
| `CUBFW_Lp` (GPU) / `BFS_MulCPU` (CPU) | `dir n_random flags` — flags: `g` global Lp, `e` observed global efficiency, `n` nodal efficiency, `l` lambda | `_Lp.txt` (Lp of the network, then of each random network), `_eff.nm`, `_lambda.txt`, `_global_efficiency.txt` (one value; unreachable pairs contribute zero) |
| `Cp` (unweighted) | `dir n_random flags` — `g` global, `n` nodal, `k` gamma | `_cp.txt`, `_cp.nm`, `_gamma.txt` |
| `Cp` (weighted) | `dir n_random [type] flags` — type `1` Barrat, `2` Onnela (default) | as above |
| `LocalEfficiency` (unweighted) | `dir n_random flags` with `g` for mean, `n` for nodal, and `r` for random-network normalization | `_leff.txt`, `_leff.nm`, `_leff_norm.txt` |
| `LocalEfficiency` (weighted) | `dir n_random flags [--normalize-weights]`, with the same output flags | as above |
| `Assortativity` (unweighted or weighted) | `dir` | `_assort.txt` (one coefficient) |
| `RichClub` (unweighted or weighted) | `dir n_random [k_max]` | `_richclub.txt` (k, observed coefficient, random mean, normalized coefficient, club size) |
| `SmallWorldProperty` | `dir` (after Lp with `l` and Cp with `k`) | `_smallWorld.txt` (sigma = gamma / lambda) |
| `Louvain_Modularity`, `Newman_Modularity_CPU`, `CUmodularity` / `CUModularity` (GPU Newman) | `dir [n_random]` | `_modu.nm` (module of each node: 1…M, 0 = isolated), `_modu.txt` (Q and number of modules of the network and of each random network) |
| `PC_CPU` | `dir` (after a modularity tool) | `_pc.nm`, `_pc_normalized.nm` |
| `Degree` | `dir` | `_deg.nm` (degree / strength) |
| `CUBC` (unweighted) | `dir` | `_bc.nm` |
| `CUBC` (weighted CPU) / `CUBC_GPU` (CUDA), both in `exefiles_weighted` | `dir` | `_bc.nm` |
| `CUEC` | `dir` | `_ec.nm`, `_evalue.txt` |
| `ConvertNII` | `dir mask.nii [mask_threshold]` | `<file>.nii` for every `.nm` file in `dir` |
| `Maslov` | `network.csr` | `<network>_Maslov.csr` (one random network) |

Definitions

- Lp = 1 / global efficiency (harmonic mean of the shortest path lengths, so
  disconnected node pairs are allowed); nodal efficiency = mean of 1/d(i,j)
  over all other nodes. Weighted distance = 1 / weight.
- `LocalEfficiency` measures how well a node's neighbours can reach each
  other through the subgraph induced by those neighbours. Paths exclude the
  center node. Each unreachable ordered pair contributes zero, and nodes
  with fewer than two neighbours have zero local efficiency. The global
  result is the mean of these values across all nodes.
- Weighted `LocalEfficiency` is available in `exefiles_weighted` and follows
  BCT `efficiency_wei(W, 2)`. For each center node i, the length of an edge
  in its neighbour subgraph is w^(-1/3). An ordered neighbour pair j, h
  contributes (w_ij w_ih)^(1/3) divided by its shortest-path length in that
  subgraph. The denominator is k_i(k_i - 1), including unreachable pairs.
  The input requires finite positive weights and symmetric weights on
  reciprocal edges. The command uses the stored weights by default.
  Add `--normalize-weights` to divide all edge weights by the network maximum
  before the calculation. Run the two modes in separate directories if
  both sets of files are needed. They use the same output names.
  See [MATLAB BCT reference](https://raw.githubusercontent.com/brainlife/BCT/9465343d33bfdfd22fd0a6f0c10235f544f0e427/BCT/2019_03_03_BCT/efficiency_wei.m).
- With `g`, the first line of `_leff.txt` is the observed mean. If
  `n_random` is positive, the following lines are the random-network means.
  With `r`, a positive number of random networks is required. The
  normalized result is the observed mean divided by the mean over the
  random networks. A zero denominator produces `nan` and a warning.
  `PAGANI_SEED` uses the same degree-preserving random-network sequence
  as the other network metrics. In weighted networks, weights move with
  their edges, preserving the weight distribution. Max-weight scaling
  therefore changes the observed and random means by the same factor,
  leaving the random-network ratio unchanged up to rounding.

- Cp is the mean of the nodal clustering coefficients over all nodes (nodes
  with degree < 2 count as 0).
- gamma = Cp / mean(Cp of random networks); lambda = Lp / mean(Lp of random
  networks); sigma = gamma / lambda. Random networks preserve the degree
  sequence (Maslov & Sneppen 2002); for weighted networks the weights move with
  the edges. Within one GUI run (or with one `PAGANI_SEED`) gamma, lambda and the
  modularity of random networks are computed from the same random networks.
- Betweenness uses unnormalized ordered node pairs, as in BCT `betweenness_bin`
  and the undirected use of BCT `betweenness_wei`. Weighted betweenness
  requires a symmetric network with finite positive weights and uses edge
  lengths 1 / weight. Each reachable pair contributes the fraction of its
  shortest paths that pass through the node, with endpoints excluded.
  Unreachable pairs and isolated nodes contribute zero. For a source, let
  d(u) and d(v) be the shortest distances to u and v. An edge u → v can
  contribute when d(u) < d(v) and d(u) + edge length and d(v) agree to a
  relative tolerance of 10⁻¹², measured against the larger value. MATLAB
  BCT uses exact floating-point equality, so values can differ for nearly
  equal paths. See the [MATLAB BCT reference](https://raw.githubusercontent.com/brainlife/BCT/9465343d33bfdfd22fd0a6f0c10235f544f0e427/BCT/2019_03_03_BCT/betweenness_wei.m).
- For weighted betweenness the GUI offers Auto, CPU, GPU and an explicit
  calibration run. Auto processes each CSR once, after network construction.
  Auto uses the matching local calibration and defaults to CPU until calibrated.
  Default threads honors PAGANI_THREADS or
  uses at most 32 threads. The GUI log gives the backend and reason per file.
- Calibration runs both algorithms on each selected network, checks numerical
  agreement and writes one result. It saves a local preference by processor,
  thread count, device, driver, algorithm revision, node and edge counts and
  isolate fraction (five-percentage-point bins), and available source batch size. GPU must beat CPU by a time
  ratio of at least 1.10. Calibration times include current device setup and
  metric computation, excluding CSR I/O. Auto retries CPU once on CUDA resource
  failures. Explicit GPU and calibration runs report those failures.
  Set `PAGANI_BC_CACHE_DIR` to a writable directory if the default cache
  location is restricted. Calibration opens the pending cache record before
  timing the two backends. An unusable cache location fails the calibration
  and preserves any previous node result.
- Run `exefiles_weighted/CUBC_GPU dir` for weighted betweenness on an NVIDIA
  GPU. The CPU and GPU commands write the same output names. Use separate
  output directories to retain both results. The GPU log reports the peak
  size in bytes of the algorithm's simultaneously allocated CUDA buffers.
- `Assortativity` follows MATLAB BCT with flag 0. Endpoints are scored by
  degree in the unweighted executable and by strength in the weighted
  executable. Each undirected edge contributes equally. An edgeless graph
  or constant endpoint scores give `nan`.
- `RichClub` writes one row for each integer k from 1 through `k_max`, which
  defaults to the largest degree. An edgeless graph gives a header-only file
  at the default. The unweighted BCT curve selects degree > k and reports
  induced edge density. The weighted BCT curve selects degree ≥ k and divides
  the total internal edge weight by the sum of the strongest E weights in
  the whole network, where E is the number of internal edges. The unweighted
  coefficient is `nan` for clubs smaller than two nodes. The weighted
  coefficient is `nan` when no nodes are excluded or no edges remain.
- Set `n_random` to 0 for the observed rich-club curve alone. Otherwise,
  `RichClub` computes the ratio to the mean of the finite random coefficients
  at each threshold. The normalized value is `nan` for a missing or zero
  random mean. The null model preserves node degrees and the edge-weight
  distribution using the same `PAGANI_SEED` as the existing network metrics.
  See the [M10 MATLAB BCT validation](M10_BCT_VALIDATION.md).
- Eigenvector centrality is the leading eigenvector, non-negative, with unit
  length.
- Participation coefficient PC = 1 − Σ_m (k_im / k_i)²; the normalised value is
  divided by its maximum (M − 1) / M.

Example script (unweighted, sparsity 5 % and 10 %, 10 random networks):

```bat
set P=C:\PAGANI\exefiles
set D=D:\study\bold
"%P%\CUCorMat.exe" "%D%" "D:\study\grey.nii" 0.2 n n s 5 10 || exit /b 1
"%P%\CUBFW_Lp.exe" "%D%\unweighted" 10 gnl || exit /b 1
"%P%\Cp.exe" "%D%\unweighted" 10 gnk || exit /b 1
"%P%\SmallWorldProperty.exe" "%D%\unweighted" || exit /b 1
"%P%\Louvain_Modularity.exe" "%D%\unweighted" 10 || exit /b 1
"%P%\PC_CPU.exe" "%D%\unweighted" || exit /b 1
"%P%\Degree.exe" "%D%\unweighted" || exit /b 1
"%P%\ConvertNII.exe" "%D%\unweighted" "D:\study\grey.nii" 0.2 || exit /b 1
```

## 5. Output files

All binary files are little-endian.

| file | layout |
|---|---|
| `.csr` | network in compressed sparse row format: int32 `R_length` (= N+1), uint32 `R[R_length]` (row offsets), uint32 `C_length`, uint32 `C[C_length]` (column indices, each edge stored in both directions); weighted files add uint32 `V_length`, float32 `V[V_length]` |
| `.nm` | nodal metric: int32 N, float32 values[N] in mask order (x fastest, then y, then z) |
| `.cormat` | upper triangle of the correlation matrix, row by row: int32 count, float32 values[count]; when count does not fit in int32 the first field is −1 followed by a uint64 count |
| `.nii` | 3D float32 NIfTI-1 image of a nodal metric, with the geometry of the mask |
| `.txt` | plain-text numbers (first line: the network itself) |

MATLAB example for reading a `.nm` file:

```matlab
fid = fopen('sub01_..._deg.nm'); n = fread(fid, 1, 'int32'); v = fread(fid, n, 'float32'); fclose(fid);
```

## 6. Memory and run time

- Network size: an unweighted network with E edges needs about 8·E bytes on
  disk and in memory (weighted: 12·E). A 1 % sparsity network of 50 000 nodes
  has 12.5 million edges (~100 MB).
- `CUCorMat` keeps the selected edges in memory; with `to_save_cormat = y` it
  also writes N(N−1)/2 floats (50 000 nodes: 5 GB). For very large N use
  `CUCorMatHr` with sparse thresholds.
- When the BOLD data do not fit in GPU memory, the construction tools stream
  them block by block (slower but no limit apart from host memory).
- `CUBFW_Lp` computes weighted networks with a GPU all-pairs algorithm
  (Floyd–Warshall) that needs N² × 4 bytes (resident on the GPU when possible,
  otherwise streamed from host memory). Unweighted networks use a GPU
  breadth-first search of 512 sources at a time, which needs no distance
  matrix (CPU breadth-first search if the network does not fit in GPU memory).
  `BFS_MulCPU` always uses the CPU.
- For a weighted network, select **Use sparse GPU for weighted shortest paths**
  directly below **Characteristic path length (Lp)** in the Qt Global Metrics
  panel. The checkbox appears when **Data → Network type** is **Weighted**.
  Selecting a shortest-path metric enables it. When using existing weighted
  CSR networks, the estimate below the checkbox shows the largest network's
  dense float32 distance matrix (4 × nodes² bytes before tile padding). Batch
  inputs are processed one at a time. GPU buffers and host streaming overhead
  are additional. The estimate does not select a backend. On the command line,
  append `--sparse` to the GPU command, for
  example `CUBFW_Lp dir 0 gen --sparse`. The setting covers Lp, global and nodal
  efficiency, and the Lp step of lambda and sigma. The exported script records
  the choice. The sparse algorithm keeps the CSR graph and one distance vector
  per active source on the GPU. Its log reports the batch size and allocated
  device-buffer bytes. For symmetric positive-weight graphs averaging at least
  32 outgoing entries per node, the sparse backend can switch each round
  between pushing from improved nodes and gathering into nodes whose distance
  could still decrease. Its log shows `traversal=push-pull` when eligible.
  Other graphs use `traversal=push`. Speed depends on the topology. Leaving the
  option unchecked selects Floyd–Warshall for weighted graphs.
  For positive-weight voxel networks of about 144,000–146,000 nodes, consider
  the sparse option to keep GPU memory use low. On an RTX 3080 Ti it used
  1.38–1.48 GB of algorithm buffers. At mean degree 100 it ran
  1.30–1.81× as fast as 32-thread CPU Dijkstra in two participants.
  At mean degree 50 it ran 1.44× as fast in one participant.
  These single-run timings compare the sparse GPU with CPU. The default
  dense GPU algorithm was not timed on these full masks. [Benchmark results](GLOBAL_EFFICIENCY_SPARSE_LP.md)
- Select **Global efficiency** in the Qt Global Metrics panel, or add `e`
  to the path-length output flags. The file contains one double-precision
  value for the observed network. Inverse distances are averaged over all
  ordered pairs of distinct nodes. The value is zero for an edgeless graph
  or a single node. Selecting Lp or nodal efficiency alongside it shares
  the same shortest-path calculation.
- Random networks multiply the cost of Lp, Cp and modularity by (1 + n_random).
  They are generated several at a time on all CPU threads (each needs about
  50 bytes per edge of working memory; the tools use at most ~3 GB for this).

## 7. Environment variables

| variable | effect |
|---|---|
| `PAGANI_SEED` | seed for random networks and Louvain (reproducible results, independent of the number of threads). With the same seed, the Lp, Cp and modularity tools use the same random networks for a network; the GUI reuses the seed for the same settings during the session, writes it into exported scripts, and restores it when a script is loaded |
| `PAGANI_THREADS` | maximum number of CPU threads |
| `PAGANI_GPU` | index of the GPU to use (default 0) |
| `PAGANI_BLOCK` | block size of the correlation tools (multiple of 96, default 4032) |

## 8. Troubleshooting

| message | what to do |
|---|---|
| *cannot write …_global_efficiency.txt* on Windows | Check write access and the full output path, including the metric suffix. On the tested build, shortening an ASCII path from 260 to 259 characters restored output. A short working folder such as `D:\pagani-run` leaves room for subject names and suffixes. |
| *no usable NVIDIA GPU found* | install the current NVIDIA driver; the GPU tools require a CUDA 12 compatible driver |
| *… and the mask (…) have different dimensions* | resample the mask to the functional images |
| *unsupported NIfTI datatype*, *.hdr/.img pair*, *NIfTI-2 file* | convert the image to a single float32 or int16 NIfTI-1 `.nii` or `.nii.gz` file (e.g. with SPM, FSL or nibabel) |
| *is truncated*, *not a valid gzip file or is corrupt* | the image file is incomplete or damaged (e.g. an interrupted copy or download); copy or export it again |
| *have the same subject name* | the working directory contains the same subject twice (e.g. `sub01.nii` and `sub01.nii.gz`); keep only one |
| *contains NaN or Inf values inside the mask* | use a mask that excludes voxels without signal, or replace NaN by 0 and exclude those voxels from the mask |
| *not enough host memory for the distance matrix* | use `BFS_MulCPU` for Lp, or fewer nodes |
| *… voxels have a constant time series* | overlay the mask on the BOLD image and inspect temporal variance within the mask. If it includes background or voxels outside functional coverage, correct the mask and rebuild the networks. With a positive correlation cutoff these voxels are isolated |
| *skip …: …_modu.nm not found* | run a modularity tool before `PC_CPU` |

Please report problems at <https://github.com/mingruixia/PAGANI-toolkit/issues>.
