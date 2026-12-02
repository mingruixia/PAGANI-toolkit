"""Regression checks for the Linux CLI and the Qt summary file contract."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "packaging" / "linux" / "export_summary.py"
HEADER = (b"network_file\tnodes\tglobal_efficiency\tLp\tundirected_edges\tdensity_pct"
          b"\tmean_degree\tCp\tmean_local_efficiency\tassortativity\n")


class SummaryExportTest(unittest.TestCase):
    def test_cli_and_atomic_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "table.tsv"

            def run(mode):
                return subprocess.run([sys.executable, str(TOOL), str(root), "--type", mode,
                                       str(output)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            graph_dir = root / "unweighted"
            graph_dir.mkdir()
            prefix = graph_dir / "样本.01.csr"
            prefix.write_bytes(struct.pack("<4I", 2, 0, 0, 0))
            (graph_dir / "样本.01_Lp.txt").write_bytes(b"inf\n9\n")
            (graph_dir / "样本.01_assort.txt").write_bytes(b"nan\n")
            (graph_dir / "样本.01_leff_norm.txt").write_bytes(b"123\n")
            # One stored arc cannot supply undirected topology counts.
            (graph_dir / "A.csr").write_bytes(struct.pack("<6I", 3, 0, 1, 1, 1, 1))
            result = run("unweighted")
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = (HEADER + b'"A.csr"\t2\t\t\t\t\t\t\t\t\n' +
                        '"样本.01.csr"\t1\t\tinf\t0\t0\t0\t\t\tnan\n'.encode())
            self.assertEqual(output.read_bytes(), expected)
            self.assertIn(b"8 missing", result.stderr)
            self.assertIn(b"1 network(s) with incompatible", result.stderr)

            (graph_dir / "样本.01_cp.txt").write_bytes(b"invalid\n")
            result = run("unweighted")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"_cp.txt", result.stderr)
            self.assertEqual(output.read_bytes(), expected)

            graph_dir.rename(root / "weighted")
            result = run("weighted")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"CSR header", result.stderr)
            self.assertEqual(output.read_bytes(), expected)


if __name__ == "__main__":
    unittest.main()
