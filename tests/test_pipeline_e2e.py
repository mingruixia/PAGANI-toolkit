"""End-to-end test: the GUI generates a script, every command is executed and
all expected outputs are produced.

On a machine without GPU the GPU-only tools are substituted by CPU builds
(CUBFW_Lp -> BFS_MulCPU, CUmodularity -> Newman_Modularity_CPU, CUCorMat /
CUBC / CUEC -> CPU-backend builds from build/test-bin).
"""
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import pagani_ref as R
from test_construct import GPU, TESTBIN, make_dataset

ROOT = Path(__file__).resolve().parents[1]
PIPE = Path(os.environ.get("PAGANI_GUI_TEST", ROOT / "build" / "src" / "gui" / "test_gui_pipeline"))
EXE = ".exe" if os.name == "nt" else ""


def fake_app(tmp_path):
    if GPU:
        return R.bin_dir()
    app = tmp_path / "app"
    for sub in ("exefiles", "exefiles_weighted"):
        d = app / sub
        d.mkdir(parents=True)
        for f in (R.bin_dir() / sub).iterdir():
            shutil.copy(f, d / f.name)
        for f in (TESTBIN / sub).iterdir():
            shutil.copy(f, d / f.name)
        shutil.copy(d / f"BFS_MulCPU{EXE}", d / f"CUBFW_Lp{EXE}")
        shutil.copy(d / f"Newman_Modularity_CPU{EXE}", d / (("CUModularity" if "weighted" in sub else "CUmodularity") + EXE))
    return app


def script_commands(script, env):
    cmds = []
    for line in script.splitlines():
        s = line.strip()
        low = s.lower()
        if low.startswith("if not defined pagani_seed set "):
            env.setdefault("PAGANI_SEED", s.split("=", 1)[1].strip('"'))
            continue
        if not s or low.startswith(("@", "rem", "echo", "if errorlevel", "goto", ":", "exit", "setlocal")):
            continue
        # forward slashes work on Windows too and keep shlex from eating backslashes
        cmds.append(shlex.split(s.replace("\\", "/"), posix=True))
    return cmds


@pytest.mark.skipif(not PIPE.exists() and not PIPE.with_suffix(".exe").exists(), reason="GUI not built")
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_gui_script_runs(tmp_path, weighted):
    app = fake_app(tmp_path)
    d, mask, thr, series = make_dataset(tmp_path, nsub=2)
    settings = {
        "workingDir": str(d), "maskFile": str(mask), "maskThreshold": str(thr), "weighted": weighted,
        "construct": True, "highResolution": False, "sparsityThreshold": True, "thresholds": "10 20",
        "groupNetwork": True, "fisherAverage": True, "saveCorMatrix": False,
        "globalLp": True, "globalCp": True, "gamma": True, "lambda": True, "sigma": True,
        "modularity": True, "modularityAlgorithm": 0, "cpType": 2, "randomNetworks": "3",
        "assortativity": True, "richClub": True, "richClubMax": "5",
        "globalLocalEfficiency": True, "nodalLocalEfficiency": True,
        "normalizedLocalEfficiency": True, "scaleLocalEfficiencyWeights": weighted,
        "nodalEfficiency": True, "betweenness": True, "bcBackend": "cpu", "nodalCp": True, "degree": True,
        "eigenvector": True, "participation": True,
    }
    sf = tmp_path / "settings.json"
    sf.write_text(json.dumps(settings))
    cp = subprocess.run([str(PIPE), "--script", str(sf), str(app)], capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr
    env = {k: v for k, v in os.environ.items() if k != "PAGANI_SEED"}
    cmds = script_commands(cp.stdout, env)
    assert env["PAGANI_SEED"] == "12345"          # one seed for all tools, written in the script
    rich_cmd, = [cmd for cmd in cmds if Path(cmd[0]).stem == "RichClub"]
    assert rich_cmd[-2:] == ["3", "5"]
    leff_cmd, = [cmd for cmd in cmds if Path(cmd[0]).stem == "LocalEfficiency"]
    assert leff_cmd[2:] == ["3", "gnr"] + (["--normalize-weights"] if weighted else [])
    assert cmds.index(leff_cmd) > 0 and Path(cmds[0][0]).stem == "CUCorMat"
    assert Path(cmds[-1][0]).stem == "ConvertNII"
    for cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        assert r.returncode == 0, f"{cmd}\n{r.stdout}\n{r.stderr}"
    net = d / ("weighted" if weighted else "unweighted")
    mask_voxels = np.asanyarray(nib.load(mask).dataobj).ravel(order="F") >= thr
    csrs = sorted(net.glob("*.csr"))
    assert len(csrs) == 2 * 2 + 2  # two subjects + group network, two sparsities
    for c in csrs:
        stem = str(c)[:-4]
        for suffix in ("_Lp.txt", "_lambda.txt", "_cp.txt", "_gamma.txt", "_smallWorld.txt", "_modu.txt",
                       "_eff.nii", "_cp.nii", "_deg.nii", "_ec.nii", "_pc.nii", "_pc_normalized.nii", "_modu.nii"):
            assert Path(stem + suffix).exists(), stem + suffix
        assert Path(stem + "_bc.nii").exists()
        assort = R.read_first_number(stem + "_assort.txt")
        assert np.isnan(assort) or -1 <= assort <= 1
        rich = np.loadtxt(stem + "_richclub.txt", ndmin=2)
        np.testing.assert_array_equal(rich[:, 0], np.arange(1, 6))
        degree = np.diff(R.read_csr(c)[0].indptr)
        expected = [np.count_nonzero(degree >= k if weighted else degree > k) for k in range(1, 6)]
        np.testing.assert_array_equal(rich[:, 4], expected)

        nodal = R.read_nm(stem + "_leff.nm")
        image = np.asanyarray(nib.load(stem + "_leff.nii").dataobj).ravel(order="F")
        np.testing.assert_array_equal(image[mask_voxels], nodal)
        np.testing.assert_array_equal(image[~mask_voxels], 0.0)
        means = np.loadtxt(stem + "_leff.txt")
        assert means.shape == (4,)
        assert means[0] == pytest.approx(nodal.mean(), rel=1e-5, abs=1e-8)
        normalized = R.read_first_number(stem + "_leff_norm.txt")
        if means[1:].mean() > 0:
            assert normalized == pytest.approx(means[0] / means[1:].mean(), rel=1e-5, abs=1e-8)
        else:
            assert np.isnan(normalized)
