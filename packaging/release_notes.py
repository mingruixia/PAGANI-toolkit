"""Write the GitHub release notes of a version from CHANGELOG.md.

    python packaging/release_notes.py v2.1.0 notes.md
"""
import sys
from pathlib import Path

tag = sys.argv[1]
if not tag.startswith("v"):
    tag = "v" + tag
version = tag[1:]
text = (Path(__file__).resolve().parents[1] / "CHANGELOG.md").read_text(encoding="utf-8")
sections = text.split("\n## ")
body = ""
for section in sections[1:]:
    heading, _, content = section.partition("\n")
    if heading.split()[:1] == [version]:
        body = content
        break
if not body:
    sys.exit(f"version {version} not found in CHANGELOG.md")
out = f"""**PAGANI Toolkit {version}**

**Download:** `PAGANI-Toolkit-{version}-win64.zip` below — unzip and run `PAGANI.exe`
(64-bit Windows 10/11, NVIDIA GPU GTX 10xx or newer with a current driver; no CUDA
installation needed). Linux (command-line tools, glibc 2.28 or newer, e.g. RHEL/Rocky 8,
Ubuntu 20.04): `PAGANI-Toolkit-{version}-linux-x64.tar.gz`.
User guide: `docs/USER_GUIDE.md` in the package; 中文说明见 `README_zh.md`.
Validation and comparison with PAGANI 2.0: `docs/VALIDATION_REPORT.md`.

"""
docs_url = f"https://github.com/mingruixia/PAGANI-toolkit/blob/{tag}/docs/"
out += body.strip().replace("](docs/", f"]({docs_url}") + "\n"
Path(sys.argv[2]).write_text(out, encoding="utf-8")
