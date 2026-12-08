#!/bin/bash
# Assemble the Linux command-line package from a CMake build directory.
#   packaging/make_package.sh [build_dir] [out_dir] [suffix]
set -euo pipefail
build=${1:-build}
out=${2:-dist}
suffix=${3-${PAGANI_PACKAGE_SUFFIX:-}}
if [[ -n $suffix && ! $suffix =~ ^[[:alnum:]][[:alnum:].-]*$ ]]; then
    echo "Invalid package suffix: $suffix" >&2
    exit 2
fi
for variant in exefiles exefiles_weighted; do
    if [[ ! -d "$build/package/$variant" ]]; then
        echo "Missing build output: $build/package/$variant" >&2
        exit 1
    fi
done
version=$(sed -n 's/^project(PAGANI_Toolkit VERSION \([0-9.]*\).*/\1/p' CMakeLists.txt)
name="PAGANI-Toolkit-$version${suffix:+-$suffix}-linux-x64"
mkdir -p "$out"
umask 022
work=$(mktemp -d)
archive=
trap 'rm -rf -- "$work"; if [[ -n $archive ]]; then rm -f -- "$archive"; fi' EXIT
archive=$(mktemp "$out/.pagani-archive.XXXXXXXX")
stage="$work/$name"
mkdir -p "$stage/docs"
cp -r "$build/package/exefiles" "$build/package/exefiles_weighted" "$stage/"
cp README.md README_zh.md CHANGELOG.md "$stage/"
[ -f LICENSE ] && cp LICENSE "$stage/"
cp docs/USER_GUIDE*.md docs/VALIDATION.md docs/VALIDATION_REPORT.md "$stage/docs/"
cp -r docs/validation "$stage/docs/"
cp docs/{GLOBAL_EFFICIENCY_SPARSE_LP,M9_WEIGHTED_BETWEENNESS_GPU,M10_BCT_VALIDATION,M10_GUI_VALIDATION,M11_RELEASE_REALDATA_VALIDATION}.md "$stage/docs/"
mkdir -p "$stage/tests/fixtures"
cp tests/fixtures/{bct_weighted_local_efficiency,bct_assortativity_rich_club}.json "$stage/tests/fixtures/"
cp legacy/doc/PAGANI_manuscript_revised.pdf "$stage/docs/" 2>/dev/null || true
cp packaging/linux/example_pipeline.sh packaging/linux/export_summary.py "$stage/"
chmod +x "$stage/example_pipeline.sh" "$stage"/exefiles/* "$stage"/exefiles_weighted/*
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -C "$work" -cf - "$name" |
    gzip -n > "$archive"
chmod 644 "$archive"
mv -f -- "$archive" "$out/$name.tar.gz"
echo "Created $out/$name.tar.gz"
