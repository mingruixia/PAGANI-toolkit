"""M10 CLI tests against pinned MATLAB BCT outputs and exact PAGANI null graphs."""
import json
from pathlib import Path

import numpy as np
import pytest

import pagani_ref as ref


CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "bct_assortativity_rich_club.json").read_text(encoding="utf-8")
)["cases"]


def matrix_for(case):
    matrix = np.zeros((case["nodes"], case["nodes"]), dtype=np.float32)
    for u, v, w in case["edges"]:
        matrix[u, v] = matrix[v, u] = w
    return matrix


def read_curve(directory):
    return np.loadtxt(directory / "network_richclub.txt", ndmin=2)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
@pytest.mark.parametrize("weighted", [False, True], ids=["binary", "weighted"])
def test_matlab_bct_agreement(tmp_path, case, weighted):
    matrix = matrix_for(case)
    ref.write_csr(tmp_path / "network.csr", matrix, weighted)
    ref.run("Assortativity", weighted, tmp_path)
    ref.run("RichClub", weighted, tmp_path, 0, case["nodes"])
    mode = "wei" if weighted else "bin"
    actual = ref.read_first_number(tmp_path / "network_assort.txt")
    expected = case["assort_" + mode]
    np.testing.assert_allclose(actual, np.nan if expected is None else expected, rtol=1e-11, atol=1e-12)
    curve = read_curve(tmp_path)
    np.testing.assert_array_equal(curve[:, 0], np.arange(1, case["nodes"] + 1))
    np.testing.assert_allclose(curve[:, 1], np.array(case["rich_" + mode], dtype=float), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(curve[:, 4], case["club_" + mode])
    assert np.isnan(curve[:, 2:4]).all()


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("edgeless", [False, True])
def test_default_degree_range(tmp_path, weighted, edgeless):
    matrix = np.zeros((4, 4)) if edgeless else matrix_for(CASES[0])
    ref.write_csr(tmp_path / "network.csr", matrix, weighted)
    ref.run("RichClub", weighted, tmp_path, 0)
    output = tmp_path / "network_richclub.txt"
    if edgeless:
        assert output.read_text().splitlines() == ["# k phi mean_phi_rand phi_norm nodes"]
    else:
        np.testing.assert_array_equal(read_curve(tmp_path)[:, 0], [1, 2])
        ref.run("RichClub", weighted, tmp_path, 0, 1)
        np.testing.assert_array_equal(read_curve(tmp_path)[:, 0], [1])


def splitmix64(x):
    mask = (1 << 64) - 1
    x = (x + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return x ^ (x >> 31)


def exact_null_graphs(source, weighted, seed, count):
    """Recover the shared stream via the existing standalone Maslov tool."""
    graph, _ = ref.read_csr(source)
    mask = (1 << 64) - 1
    topology = splitmix64(graph.shape[0])
    for indexes in (graph.indptr, graph.indices):
        for value in indexes:
            topology = splitmix64(topology ^ ((int(value) + 0x632BE59BD9B4E019 +
                                              (topology << 6) + (topology >> 2)) & mask))
    base = splitmix64(seed ^ topology)
    output = source.with_name(source.stem + "_Maslov.csr")
    for i in range(count):
        ref.run("Maslov", weighted, source, env={"PAGANI_SEED": str(splitmix64(base ^ splitmix64(i)))})
        random, _ = ref.read_csr(output)
        np.testing.assert_array_equal(np.diff(random.indptr), np.diff(graph.indptr))
        np.testing.assert_array_equal(np.sort(random.data), np.sort(graph.data))
        yield random.toarray()


def dense_reference(matrix, weighted, levels):
    """Small independent evaluator, slicing each induced submatrix like BCT."""
    degree = np.count_nonzero(matrix, axis=0)
    ranked = np.sort(matrix.ravel())[::-1]
    values = []
    for k in range(1, levels + 1):
        keep = degree >= k if weighted else degree > k
        size = np.count_nonzero(keep)
        subgraph = matrix[np.ix_(keep, keep)]
        edges = np.count_nonzero(subgraph)
        if weighted:
            values.append(subgraph.sum() / ranked[:edges].sum() if edges and size < matrix.shape[0] else np.nan)
        else:
            values.append(edges / (size * (size - 1)) if size >= 2 else np.nan)
    return np.array(values)


@pytest.mark.parametrize("weighted", [False, True])
def test_random_mean_shared_stream_and_threads(tmp_path, weighted):
    matrix = ref.modular_graph(n=28, seed=91, weighted=weighted)
    source = tmp_path / "network.csr"
    ref.write_csr(source, matrix, weighted)
    null_source = tmp_path / "maslov" / source.name
    null_source.parent.mkdir()
    null_source.write_bytes(source.read_bytes())
    levels, seed, count = 10, 743, 5
    draws = list(exact_null_graphs(null_source, weighted, seed, count))
    assert any(not np.array_equal(draws[0], graph) for graph in draws[1:])
    coefficients = np.array([dense_reference(graph, weighted, levels) for graph in draws])
    finite_count = np.isfinite(coefficients).sum(axis=0)
    mean = np.divide(np.nansum(coefficients, axis=0), finite_count, out=np.full(levels, np.nan), where=finite_count > 0)
    observed, _ = ref.read_csr(source)
    phi = dense_reference(observed.toarray(), weighted, levels)
    normalized = np.divide(phi, mean, out=np.full(levels, np.nan), where=mean > 0)

    env = {"PAGANI_SEED": str(seed), "PAGANI_THREADS": "1"}
    ref.run("RichClub", weighted, tmp_path, count, levels, env=env)
    actual = read_curve(tmp_path)
    np.testing.assert_allclose(actual[:, 1:4], np.column_stack([phi, mean, normalized]), atol=1e-12)
    result = (tmp_path / "network_richclub.txt").read_bytes()
    ref.run("RichClub", weighted, tmp_path, count, levels, env={**env, "PAGANI_THREADS": "4"})
    assert (tmp_path / "network_richclub.txt").read_bytes() == result


def test_undefined_observed_can_have_defined_random_mean(tmp_path):
    case = next(case for case in CASES if case["name"] == "unconnected_hubs_and_isolate")
    ref.write_csr(tmp_path / "network.csr", matrix_for(case), True)
    ref.run("RichClub", True, tmp_path, 16, 2, env={"PAGANI_SEED": "743"})
    level = read_curve(tmp_path)[1]
    assert np.isnan(level[1]) and level[2] > 0 and np.isnan(level[3]) and level[4] == 2


@pytest.mark.parametrize("tool,args", [("Assortativity", ()), ("RichClub", (0,))])
@pytest.mark.parametrize("values,has_weights,weighted,reason", [
    ([[0, 1], [0, 0]], False, False, "not symmetric"),
    ([[0, 1], [.5, 0]], True, True, "weights are not symmetric"),
    ([[0, -1], [-1, 0]], True, True, "require positive weights"),
    ([[0, np.nan], [np.nan, 0]], True, True, "require positive weights"),
    ([[0, np.inf], [np.inf, 0]], True, True, "require positive weights"),
    ([[0, 1], [1, 0]], False, True, "weighted network is required"),
])
def test_invalid_networks(tmp_path, tool, args, values, has_weights, weighted, reason):
    ref.write_csr(tmp_path / "network.csr", values, has_weights)
    result = ref.run(tool, weighted, tmp_path, *args, check=False)
    assert result.returncode == 1 and reason in result.stderr
    assert not list(tmp_path.glob("*.txt"))


@pytest.mark.parametrize("args", [(-1,), (100001,), (0, 0), (0, -1), (0, "x"), (0, 2147483648)])
def test_invalid_random_count_or_level(tmp_path, args):
    result = ref.run("RichClub", False, tmp_path, *args, check=False)
    assert result.returncode == 2

