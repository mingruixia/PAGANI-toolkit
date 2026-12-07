"""Regression checks for the CLI and the Qt summary file contract."""
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "packaging" / "linux" / "export_summary.py"
HEADER = (b"network_file\tnodes\tglobal_efficiency\tLp\tundirected_edges\tdensity_pct"
          b"\tmean_degree\tCp\tmean_local_efficiency\tassortativity\n")


class SummaryExportTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.output = self.root / "table.tsv"

    def export(self, mode, output=None, umask=None):
        command = [sys.executable, str(TOOL)]
        if umask is not None:
            command = [sys.executable, "-c",
                       "import os, runpy, sys; os.umask(int(sys.argv.pop(1), 8)); "
                       "runpy.run_path(sys.argv.pop(1), run_name='__main__')",
                       umask, str(TOOL)]
        return subprocess.run([*command, str(self.root), "--type", mode, str(output or self.output)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_observed_values_and_missing_fields(self):
        graph_dir = self.root / "unweighted"
        graph_dir.mkdir()
        (graph_dir / "样本.01.csr").write_bytes(struct.pack("<4I", 2, 0, 0, 0))
        (graph_dir / "样本.01_Lp.txt").write_bytes(b"inf\n9\n")
        (graph_dir / "样本.01_assort.txt").write_bytes(b"nan\n")
        (graph_dir / "样本.01_leff_norm.txt").write_bytes(b"123\n")
        # One stored arc cannot supply undirected topology counts.
        (graph_dir / "A.csr").write_bytes(struct.pack("<6I", 3, 0, 1, 1, 1, 1))
        result = self.export("unweighted")
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = (HEADER + b'"A.csr"\t2\t\t\t\t\t\t\t\t\n' +
                    '"样本.01.csr"\t1\t\tinf\t0\t0\t0\t\t\tnan\n'.encode())
        self.assertEqual(self.output.read_bytes(), expected)
        self.assertIn(b"8 missing", result.stderr)
        self.assertIn(b"1 network(s) with incompatible", result.stderr)

    def test_invalid_metric_preserves_previous_output(self):
        graph_dir = self.root / "unweighted"
        graph_dir.mkdir()
        (graph_dir / "toy.csr").write_bytes(struct.pack("<4I", 2, 0, 0, 0))
        (graph_dir / "toy_cp.txt").write_bytes(b"invalid\n")
        self.output.write_bytes(b"previous table\n")
        result = self.export("unweighted")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"_cp.txt", result.stderr)
        self.assertEqual(self.output.read_bytes(), b"previous table\n")

    def test_weighted_success_and_missing_weights(self):
        graph_dir = self.root / "weighted"
        graph_dir.mkdir()
        csr = graph_dir / "toy.csr"
        header = struct.pack("<7I", 3, 0, 1, 2, 2, 1, 0)
        csr.write_bytes(header + struct.pack("<Iff", 2, 0.5, 0.5))
        result = self.export("weighted")
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = HEADER + b'"toy.csr"\t2\t\t\t1\t100\t1\t\t\t\n'
        self.assertEqual(self.output.read_bytes(), expected)
        for suffix, content in [("global_efficiency", "0.5"), ("Lp", "2\n3"),
                                ("cp", "0"), ("leff", "0"), ("assort", "nan")]:
            (graph_dir / ("toy_" + suffix + ".txt")).write_text(content + "\n")
        result = self.export("weighted")
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = HEADER + b'"toy.csr"\t2\t0.5\t2\t1\t100\t1\t0\t0\tnan\n'
        self.assertEqual(self.output.read_bytes(), expected)
        csr.write_bytes(header)
        result = self.export("weighted")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"CSR header", result.stderr)
        self.assertEqual(self.output.read_bytes(), expected)

    def test_missing_empty_and_invalid_destination(self):
        result = self.export("unweighted")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"unweighted", result.stderr)
        graph_dir = self.root / "unweighted"
        graph_dir.mkdir()
        result = self.export("unweighted")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"No .csr networks", result.stderr)
        (graph_dir / "toy.csr").write_bytes(struct.pack("<4I", 2, 0, 0, 0))
        bad_output = self.root / "summary.csv"
        result = self.export("unweighted", output=bad_output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"ending in .tsv", result.stderr)
        self.assertFalse(bad_output.exists())
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(os.name == "posix", "requires POSIX permissions")
    def test_output_permissions_follow_umask(self):
        graph_dir = self.root / "unweighted"
        graph_dir.mkdir()
        (graph_dir / "toy.csr").write_bytes(struct.pack("<4I", 2, 0, 0, 0))
        for mask, mode in [("027", 0o640), ("077", 0o600)]:
            result = self.export("unweighted", umask=mask)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), mode)


if __name__ == "__main__":
    unittest.main()
