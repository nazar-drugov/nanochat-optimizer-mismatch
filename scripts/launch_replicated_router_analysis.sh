#!/usr/bin/env bash
# Run on the cluster after the complete selected-LR grid has been verified.
# Existing scientific extractors/statistics; no GPU training or model loading.
set -euo pipefail
if [[ $# != 2 ]]; then echo "usage: $0 PINNED_REPO WORK_DIR" >&2; exit 64; fi
repo=$(realpath "$1")
work=$(realpath "$2")
[[ -x "$repo/.venv/bin/python" && -f "$work/selected_runs.csv" &&
   -f "$work/grid_runs.csv" && -f "$work/matched_selections.csv" ]]
exec 9>"$work/launch.lock"
flock -n 9 || { echo "Another launcher holds the lock" >&2; exit 1; }
[[ ! -e "$work/jobids.tsv" ]] || { echo "Existing submission ledger; inspect before any retry" >&2; exit 1; }
"$repo/.venv/bin/python" - "$work" <<'PY'
import csv,sys
from pathlib import Path
w=Path(sys.argv[1])
for file,count in [('selected_runs.csv',1440),('grid_runs.csv',2559),('matched_selections.csv',288)]:
    with (w/file).open() as stream:
        n=sum(1 for _ in csv.DictReader(stream))
    if n!=count: raise ValueError(f'{file}: {n}, expected {count}')
PY
mkdir -p "$work/logs"
cat > "$work/analyze.sh" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
repo=$1; work=$2; job=$3
cd "$repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
py=.venv/bin/python
case "$job" in
meta) "$py" -m scripts.router_mechanism_extract "$work/selected_runs.csv" --out-dir "$work/selected-meta" --metadata-only ;;
docs) "$py" -m scripts.router_mechanism_extract "$work/selected_runs.csv" --out-dir "$work/selected-docs" ;;
grid) "$py" -m scripts.router_mechanism_extract "$work/grid_runs.csv" --out-dir "$work/grid" --endpoint-only ;;
tokens)
    es=(1 4 8 16); ds=(starcoderdata wikitext103)
    e=${es[$((SLURM_ARRAY_TASK_ID/2))]}; d=${ds[$((SLURM_ARRAY_TASK_ID%2))]}
    "$py" -m scripts.router_mechanism_tokens --states "$work/selected-meta/states.csv" --out "$work/router-shards/e${e}-${d}" --expert-count "$e" --dataset "$d" ;;
combine) "$py" -m scripts.router_mechanism_route_shards --states "$work/selected-meta/states.csv" --shards "$work/router-shards" --out "$work/combined" --merge-documents ;;
model)
    "$py" -m scripts.router_mechanism_model --states "$work/selected-meta/states.csv" --intervals "$work/combined/route_intervals.csv" --grid "$work/grid/states.csv" --out "$work/model"
    "$py" -m scripts.replicated_router_summary --endpoint "$work/matched_selections.csv" --mechanism "$work/model/matched_learning_minima.csv" --out "$work/matched-router" ;;
docstats)
    # Exact same ordering/state references except node-local device numbers.
    "$py" -m scripts.verify_router_extract_identity "$work/selected-meta/states.csv" "$work/selected-docs/states.csv"
    "$py" -m scripts.router_mechanism_documents --input "$work/selected-docs" --router-documents "$work/combined/document_router.npz" --out "$work/documents-model" --repetitions 10000 ;;
threshold) "$py" -m scripts.router_mechanism_threshold_bootstrap --input "$work/selected-docs" --out "$work/threshold-bootstrap" --repetitions 10000 --all-five-horizons ;;
intervals) "$py" -m scripts.router_mechanism_interval_export --states "$work/selected-meta/states.csv" --routes "$work/combined" --out "$work/interval-export.csv.gz" ;;
*) exit 64 ;;
esac
BATCH
bash -n "$work/analyze.sh"
# Use durable ledger IDs; do not rerun a partially submitted graph blindly.
submit() {
    local task=$1 mem=$2 time=$3; shift 3
    local id
    id=$(sbatch --parsable --partition=mit_preemptable --cpus-per-task=2 --mem="$mem" --time="$time" --requeue \
      --job-name="router-full-$task" --output="$work/logs/$task-%A_%a.log" --chdir="$repo" "$@" "$work/analyze.sh" "$repo" "$work" "$task")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]]
    printf '%s\t%s\n' "$task" "$id" >> "$work/jobids.tsv"
    printf '%s\n' "$id"
}
meta=$(submit meta 10G 03:00:00)
docs=$(submit docs 24G 12:00:00)
grid=$(submit grid 10G 03:00:00)
tokens=$(submit tokens 12G 12:00:00 --dependency="afterok:$meta" --array=0-7%2)
combined=$(submit combine 24G 08:00:00 --dependency="afterok:$tokens")
submit model 24G 08:00:00 --dependency="afterok:$meta:$grid:$combined"
submit docstats 32G 12:00:00 --dependency="afterok:$docs:$combined"
submit threshold 24G 08:00:00 --dependency="afterok:$docs"
submit intervals 12G 04:00:00 --dependency="afterok:$combined"
cat "$work/jobids.tsv"
