#!/bin/bash
# Example PAGANI analysis on Linux (unweighted networks at 5 % and 10 %
# sparsity, 10 random networks).  Adjust the paths and options; see
# docs/USER_GUIDE.md, section 4, for every tool and its arguments.
set -e
path_flags=gnl
if [[ ${1:-} == --full ]]; then
    path_flags=genl
    shift
fi
if [[ ( $# -ne 0 && $# -ne 2 ) || ${1:-} == --* || ${2:-} == --* ]]; then
    echo "Usage: $0 [--full] [bold_directory mask_file]" >&2
    exit 2
fi
toolkit="$(cd "$(dirname "$0")" && pwd)"
P="$toolkit/exefiles"
D=${1:-/data/study/bold}                     # one 4D image (.nii or .nii.gz) per subject
MASK=${2:-/data/study/grey.nii.gz}
export PAGANI_SEED=12345                      # same random networks for lambda, gamma, sigma

"$P/CUCorMat" "$D" "$MASK" 0.2 n n s 5 10
"$P/CUBFW_Lp" "$D/unweighted" 10 "$path_flags"
"$P/Cp" "$D/unweighted" 10 gnk
"$P/SmallWorldProperty" "$D/unweighted"
"$P/Degree" "$D/unweighted"
if [[ $path_flags == genl ]]; then
    "$P/LocalEfficiency" "$D/unweighted" 0 g
    "$P/Assortativity" "$D/unweighted"
fi
"$P/ConvertNII" "$D/unweighted" "$MASK" 0.2
python3 "$toolkit/export_summary.py" "$D" --type unweighted "$D/unweighted-summary.tsv"
