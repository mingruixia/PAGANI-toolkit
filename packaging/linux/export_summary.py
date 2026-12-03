#!/usr/bin/env python3
"""Export existing PAGANI network results in the Qt summary TSV format."""

import argparse
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile


HEADER = ("network_file", "nodes", "global_efficiency", "Lp", "undirected_edges",
          "density_pct", "mean_degree", "Cp", "mean_local_efficiency", "assortativity")
METRICS = (("global_efficiency", "_global_efficiency.txt"), ("Lp", "_Lp.txt"),
           ("Cp", "_cp.txt"), ("mean_local_efficiency", "_leff.txt"),
           ("assortativity", "_assort.txt"))
DECIMAL = re.compile(rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def dimensions(path, weighted):
    """Read CSR offsets and lengths only, following the GUI header checks."""
    with path.open("rb") as stream:
        try:
            rows, first = struct.unpack("<iI", stream.read(8))
            if rows >= 2 and first == 0:
                stream.seek(4 * rows)
                last, entries = struct.unpack("<II", stream.read(8))
                weight_offset = 8 + 4 * (rows + entries)
                size = os.fstat(stream.fileno()).st_size
                if last == entries:
                    if not weighted and size == weight_offset:
                        return rows - 1, entries
                    if size == weight_offset + 4 + 4 * entries:
                        stream.seek(weight_offset)
                        if struct.unpack("<I", stream.read(4))[0] == entries:
                            return rows - 1, entries
        except struct.error:
            pass
    raise ValueError("Invalid CSR header: {}".format(path))


def observed(path):
    try:
        with path.open("rb") as stream:
            raw = stream.readline().strip()
    except FileNotFoundError:
        return ""
    if raw.lower() in (b"nan", b"inf", b"+inf", b"-inf"):
        return raw.decode("ascii")
    if DECIMAL.fullmatch(raw):
        value = float(raw)
        mantissa = raw.lower().split(b"e", 1)[0]
        if math.isfinite(value) and (value != 0 or not re.search(rb"[1-9]", mantissa)):
            return raw.decode("ascii")
    raise ValueError("Invalid observed value: {}".format(path))


def export(workdir, mode, destination):
    folder = workdir / mode
    # Match Qt's case-sensitive ordering by UTF-16 code units.
    networks = sorted((p for p in folder.iterdir() if p.name.endswith(".csr") and p.is_file()),
                      key=lambda p: p.name.encode("utf-16-be"))
    if not networks:
        raise ValueError("No .csr networks in {}".format(folder))
    if not destination.name.lower().endswith(".tsv"):
        raise ValueError("Choose an output filename ending in .tsv")

    missing = incompatible = 0
    # The private directory protects intermediate output. Creating the file
    # normally inside it lets the final file inherit the caller's umask.
    with tempfile.TemporaryDirectory(dir=str(destination.parent)) as scratch:
        temporary = Path(scratch) / "summary.tsv"
        with temporary.open("w", encoding="utf-8", newline="") as table:
            table.write("\t".join(HEADER) + "\n")
            for path in networks:
                nodes, entries = dimensions(path, mode == "weighted")
                values = {key: observed(path.with_name(path.name[:-4] + suffix))
                          for key, suffix in METRICS}
                missing += sum(value == "" for value in values.values())
                values["network_file"] = '"' + path.name.replace('"', '""') + '"'
                values["nodes"] = str(nodes)
                possible = nodes * (nodes - 1)
                if entries % 2 == 0 and entries <= possible:
                    values["undirected_edges"] = str(entries // 2)
                    values["density_pct"] = format(100.0 * entries / possible if possible else 0, ".17g")
                    values["mean_degree"] = format(entries / nodes, ".17g")
                else:
                    incompatible += 1
                table.write("\t".join(values.get(key, "") for key in HEADER) + "\n")
        os.replace(temporary, destination)
    return len(networks), missing, incompatible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path, help="study folder containing the selected network subfolder")
    parser.add_argument("--type", required=True, choices=("weighted", "unweighted"), dest="mode")
    parser.add_argument("output", type=Path, help="destination .tsv file")
    args = parser.parse_args()
    try:
        count, missing, incompatible = export(args.workdir, args.mode, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, "{}\n".format(error))
    print("Exported {} network(s) to {}".format(count, args.output))
    if missing:
        print("{} missing metric value(s) left blank".format(missing), file=sys.stderr)
    if incompatible:
        print("{} network(s) with incompatible counts; topology left blank".format(incompatible),
              file=sys.stderr)


if __name__ == "__main__":
    main()
