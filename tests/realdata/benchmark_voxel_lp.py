"""Benchmark PAGANI sparse weighted Lp on a subsample of native-resolution voxels.

Usage: python tests/realdata/benchmark_voxel_lp.py SESSION PACKAGE OUTPUT
SESSION is one fMRIPrep BIDS session in MNI152NLin2009cAsym res-2 space.
OUTPUT must be new, outside the source dataset. Derived subject data stay there.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import nibabel as nib
import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra

from prepare_fmriprep import SPACE, confounds, bandpass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pagani_ref as ref

EXE_SUFFIX = ".exe" if os.name == "nt" else ""


def unique(directory, pattern):
    paths = list(directory.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one {pattern}, found {len(paths)} in {directory}")
    return paths[0]


def build_input(session, output, nodes, seed):
    func = session / "func"
    bold = unique(func, f"*task-rest_run-01_{SPACE}_desc-preproc_bold.nii.gz")
    gm = nib.load(unique(session / "anat", f"*_{SPACE}_label-GM_probseg.nii.gz"))
    mask = nib.load(unique(func, f"*task-rest_run-01_{SPACE}_desc-brain_mask.nii.gz"))
    img = nib.load(bold, keep_file_open=True)
    for other in (gm, mask):
        if img.shape[:3] != other.shape or not np.allclose(img.affine, other.affine):
            raise ValueError("Input BOLD, GM and brain-mask grids must match")
    eligible = np.flatnonzero(((gm.get_fdata() >= 0.2) & (mask.get_fdata() > 0)).ravel(order="F"))
    indices = np.sort(np.random.default_rng(seed).choice(eligible, nodes, replace=False))
    tr = float(img.header.get_zooms()[3])
    design = confounds(unique(func, "*task-rest_run-01_desc-confounds_timeseries.tsv"))
    frames = img.shape[3]
    if design.shape[0] != frames or tr <= 0:
        raise ValueError("Invalid frame count or TR")
    y = np.empty((frames, nodes), dtype=np.float32)
    for t in range(frames):
        y[t] = np.asarray(img.dataobj[..., t], dtype=np.float32).ravel(order="F")[indices]
    for first in range(0, nodes, 4096):
        block = y[:, first:first + 4096].astype(np.float64)
        beta, *_ = np.linalg.lstsq(design, block, rcond=None)
        y[:, first:first + 4096] = bandpass(block - design @ beta, tr) + 100
    if not np.isfinite(y).all():
        raise ValueError("Non-finite time series after denoising")
    volume = np.zeros(img.shape[:3], dtype='<f4', order="F")
    flat = volume.ravel(order="F")
    if not np.shares_memory(flat, volume):
        raise ValueError("Could not create a flat view of the NIfTI volume")
    flat[indices] = 1
    nib.save(nib.Nifti1Image(volume.astype(np.uint8), img.affine), output / "mask.nii.gz")
    series = output / "bold"
    series.mkdir()
    header = nib.Nifti1Image(np.empty((1, 1, 1), dtype='<f4'), img.affine).header
    header.set_data_shape(img.shape)
    header.set_zooms(img.header.get_zooms())
    header.set_xyzt_units("mm", "sec")
    header.set_data_offset(352)
    header.set_slope_inter(1, 0)
    with gzip.open(series / "run.nii.gz", "wb", compresslevel=1) as stream:
        stream.write(header.binaryblock + bytes(4))
        for row in y:
            flat[indices] = row
            stream.write(volume.tobytes(order="F"))
    return dict(nodes=nodes, eligible_voxels=len(eligible), frames=frames, tr=tr,
                seed=seed, selected_index_sha256=hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest())


def timed(command, log):
    start = time.perf_counter()
    with log.open("wb") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return time.perf_counter() - start


def compare_cpu(output, package, results, threads):
    """Compare every node against CPU Dijkstra in a separate output directory."""
    netdir = output / "bold" / "weighted"
    cpu_dir = output / "cpu-reference"
    cpu_dir.mkdir()
    csr = unique(netdir, "*.csr")
    shutil.copyfile(csr, cpu_dir / csr.name)
    env = dict(os.environ, PAGANI_THREADS=str(threads))
    start = time.perf_counter()
    with (output / "cpu.log").open("wb") as log:
        subprocess.run([package / ("BFS_MulCPU" + EXE_SUFFIX), cpu_dir, "0", "gen"], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = time.perf_counter() - start
    cpu = ref.read_nm(unique(cpu_dir, "*_eff.nm"))
    gpu = ref.read_nm(unique(netdir, "*_eff.nm"))
    eg = ref.read_first_number(unique(cpu_dir, "*_global_efficiency.txt"))
    lp = ref.read_first_number(unique(cpu_dir, "*_Lp.txt"))
    np.testing.assert_allclose(gpu, cpu, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(results["global_efficiency"], eg, rtol=1e-8)
    np.testing.assert_allclose(results["Lp"], lp, rtol=1e-5)
    results.update(cpu_threads=threads, cpu_wall_s=elapsed, cpu_global_efficiency=eg, cpu_Lp=lp,
                   full_max_abs_node_error=float(np.max(np.abs(cpu - gpu))),
                   full_abs_global_error=abs(eg - results["global_efficiency"]))


def graph_stats(graph, weighted, args):
    n = graph.shape[0]
    if not weighted or n != args.nodes:
        raise ValueError(f"Expected a weighted {args.nodes}-node graph, got {n} nodes (weighted={weighted})")
    if (graph != graph.T).nnz:
        raise ValueError("Expected a symmetric weighted graph")
    if not graph.nnz:
        raise ValueError("The constructed graph has no edges")
    lo, hi = float(graph.data.min()), float(graph.data.max())
    if not np.isfinite(graph.data).all() or lo <= 0:
        raise ValueError(f"Expected positive finite weights, got range [{lo}, {hi}]")
    degree = np.diff(graph.indptr)
    mean_degree = float(degree.mean())
    if abs(mean_degree - args.degree) > max(0.02, 1 / n):
        raise ValueError(f"Expected mean degree {args.degree}, got {mean_degree}")
    components, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    stats = dict(edges=graph.nnz // 2, mean_degree=mean_degree, max_degree=int(degree.max()),
                 degree_quantiles=np.quantile(degree, [0, .25, .5, .75, 1]).tolist(),
                 isolates=int((degree == 0).sum()), components=int(components),
                 largest_component=int(sizes.max()), density_pct=100 * mean_degree / (n - 1),
                 weight_range=[lo, hi])
    return stats, degree, labels, sizes


def run_sparse_lp(tool, netdir, out, results):
    query = ["nvidia-smi", "-i", os.environ.get("PAGANI_GPU", "0"), "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"]
    baseline = int(subprocess.check_output(query, text=True).strip())
    memory_log = out / "gpu-memory-mib.csv"
    lp_log = out / "lp.log"
    with memory_log.open("w") as stream:
        monitor = subprocess.Popen([*query, "-lms", "500"], stdout=stream)
        try:
            results["sparse_wall_s"] = timed([tool, netdir, "0", "gen", "--sparse"], lp_log)
        finally:
            monitor.terminate()
            monitor.wait()
    samples = [int(line) for line in memory_log.read_text().splitlines() if line.strip().isdigit()]
    if not samples:
        raise ValueError(f"No GPU memory samples were recorded in {memory_log}")
    match = re.search(r"batch=(\d+) device_buffer_bytes=(\d+)", lp_log.read_text(errors="replace"))
    if not match:
        raise ValueError(f"Missing sparse CUDA batch and buffer statistics in {lp_log}")
    batch, buffer_bytes = map(int, match.groups())
    results.update(batch=batch, cuda_buffer_bytes=buffer_bytes, board_baseline_mib=baseline,
                   board_sampled_peak_mib=max(samples), board_samples=len(samples))


def check_nodes(graph, degree, labels, sizes, seed, netdir, out):
    n = graph.shape[0]
    values = ref.read_nm(unique(netdir, "*_eff.nm"))
    if len(values) != n or not np.isfinite(values).all():
        raise ValueError(f"Expected {n} finite nodal efficiencies, got {len(values)} values")
    eg = ref.read_first_number(unique(netdir, "*_global_efficiency.txt"))
    lp = ref.read_first_number(unique(netdir, "*_Lp.txt"))
    np.testing.assert_allclose(values[degree == 0], 0, atol=0, rtol=0)
    np.testing.assert_allclose(eg, values.mean(dtype=float), rtol=1e-7)
    # The observed Lp file is written with six significant digits.
    np.testing.assert_allclose(lp, 1 / eg, rtol=1e-5)

    order = np.argsort(degree, kind="stable")
    largest = np.flatnonzero(labels == sizes.argmax())
    random_sources = np.random.default_rng(seed + 1).choice(largest, min(16, len(largest)), replace=False)
    sources = np.unique(np.r_[order[np.linspace(0, n - 1, 20, dtype=int)], random_sources])
    lengths = graph.copy()
    lengths.data = 1.0 / lengths.data
    distances = dijkstra(lengths, indices=sources)
    distances[np.arange(len(sources)), sources] = np.inf
    reference = (1 / distances).sum(axis=1) / (n - 1)
    np.testing.assert_allclose(values[sources], reference, rtol=1e-6, atol=1e-8)
    errors = np.abs(values[sources] - reference)
    with (out / "node-check.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["node_zero_based", "degree", "component_size", "gpu", "scipy", "absolute_error"])
        writer.writerows(zip(sources, degree[sources], sizes[labels[sources]], values[sources], reference, errors))
    return dict(global_efficiency=eg, Lp=lp, checked_sources=len(sources), max_abs_error=float(errors.max()))


def benchmark(args):
    if args.nodes < 2 or not 0 < args.degree < args.nodes - 1:
        raise ValueError("Expected 0 < mean degree < nodes - 1")
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads must be positive")
    out = args.output.resolve()
    if out.is_relative_to(args.session.resolve()):
        raise ValueError("Choose an output directory outside the source dataset session")
    package_root = args.package.resolve()
    package = package_root / "exefiles_weighted"
    constructor = package / ("CUCorMatHr" + EXE_SUFFIX)
    tool = package / ("CUBFW_Lp" + EXE_SUFFIX)
    out.mkdir(parents=True, exist_ok=False)
    results = dict(nodes=args.nodes, requested_mean_degree=args.degree, seed=args.seed,
                   output_dir=str(out), package_dir=str(package_root))
    result_file = out / "results.json"
    pending_file = out / "results.json.tmp"

    def checkpoint(phase, status="running"):
        results.update(phase=phase, status=status)
        pending_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        pending_file.replace(result_file)

    try:
        checkpoint("package_preflight")
        required = [constructor, tool]
        if args.cpu_reference:
            required.append(package / ("BFS_MulCPU" + EXE_SUFFIX))
        # On Windows the paths already have an .exe suffix. The subprocess
        # launch checks the executable format, while POSIX needs the execute bit.
        missing = [path for path in required
                   if not path.is_file() or (os.name != "nt" and not os.access(path, os.X_OK))]
        if tool not in missing:
            results["binary_sha256"] = hashlib.sha256(tool.read_bytes()).hexdigest()
        if missing:
            programs = ", ".join(map(str, missing))
            raise FileNotFoundError("Missing or non-executable PAGANI programs: " + programs)

        checkpoint("input_preparation")
        results.update(build_input(args.session, out, args.nodes, args.seed))
        print("Denoising and voxel selection complete", flush=True)

        checkpoint("graph_construction")
        density = 100 * args.degree / (args.nodes - 1)
        netdir = out / "bold" / "weighted"
        results["construction_s"] = timed(
            [constructor, out / "bold", out / "mask.nii.gz",
             "0.5", "n", "s", "p", format(density, ".14g")], out / "construct.log")

        checkpoint("graph_validation")
        graph, weighted = ref.read_csr(unique(netdir, "*.csr"))
        stats, degree, labels, sizes = graph_stats(graph, weighted, args)
        results.update(stats)
        print("Graph ready:", results["edges"], "edges;", results["isolates"], "isolates", flush=True)

        checkpoint("gpu_lp")
        run_sparse_lp(tool, netdir, out, results)
        checkpoint("node_validation")
        results.update(check_nodes(graph, degree, labels, sizes, args.seed, netdir, out))
        if args.cpu_reference:
            checkpoint("cpu_reference")
            compare_cpu(out, package, results, args.cpu_threads)
        checkpoint("complete", status="complete")
    except (Exception, KeyboardInterrupt) as error:
        results.update(error=str(error), error_type=type(error).__name__)
        try:
            checkpoint(results["phase"], status="failed")
        except OSError as write_error:
            print(f"Could not write {result_file}: {write_error}", file=sys.stderr)
        raise
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("session", "package", "output"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--nodes", type=int, default=60000)
    ap.add_argument("--degree", type=float, default=100)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--cpu-reference", action="store_true", help="Also run full CPU Dijkstra after the GPU")
    ap.add_argument("--cpu-threads", type=int, default=32, help="CPU reference thread count")
    benchmark(ap.parse_args())
