#!/bin/bash
# Example PAGANI analysis on Linux (unweighted networks at 5 % and 10 %
# sparsity, 10 random networks). See docs/USER_GUIDE.md for tool arguments.
set -euo pipefail
usage() {
    echo "Usage: $0 [--full] [--summary path.tsv] [bold_directory mask_file]" >&2
    exit 2
}

path_flags=gnl
summary=
while (( $# )); do
    case $1 in
        --full) path_flags=genl; shift ;;
        --summary)
            [[ $# -ge 2 && -n $2 && $2 != --* ]] || usage
            summary=$2
            shift 2
            ;;
        --*) usage ;;
        *) break ;;
    esac
done
[[ $# -eq 0 || ( $# -eq 2 && $2 != --* ) ]] || usage
toolkit="$(cd "$(dirname "$0")" && pwd)"
P="$toolkit/exefiles"
D=${1:-/data/study/bold}                     # one 4D image (.nii or .nii.gz) per subject
MASK=${2:-/data/study/grey.nii.gz}
summary=${summary:-"$D/unweighted-summary.tsv"}
[[ ${summary,,} == *.tsv ]] || usage
required=(CUCorMat CUBFW_Lp Cp SmallWorldProperty Degree ConvertNII)
if [[ $path_flags == genl ]]; then
    required+=(LocalEfficiency Assortativity)
fi
missing=()
for tool in "${required[@]}"; do
    if [[ ! -f "$P/$tool" || ! -x "$P/$tool" ]]; then
        missing+=("$P/$tool (missing or not executable)")
    fi
done
if [[ ! -f "$toolkit/export_summary.py" || ! -r "$toolkit/export_summary.py" ]]; then
    missing+=("$toolkit/export_summary.py (missing or not readable)")
fi
if ! command -v python3 >/dev/null; then
    missing+=("python3 (required to export the summary)")
fi
if (( ${#missing[@]} )); then
    printf 'Cannot start PAGANI example. Missing requirements:\n' >&2
    printf '  %s\n' "${missing[@]}" >&2
    exit 1
fi
export PAGANI_SEED=12345                      # same random networks for lambda, gamma, sigma

# Mask threshold 0.2, no group network, no saved correlation matrix,
# and sparsity thresholds of 5 and 10 percent.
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
python3 "$toolkit/export_summary.py" "$D" --type unweighted "$summary"
