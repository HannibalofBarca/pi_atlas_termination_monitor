#!/usr/bin/env bash
# Upload the four Pi-Atlas detector checkpoints to their own PUBLIC HF model repos (params + norm-stats assets +
# metadata, no optimizer state) with their model cards. CPU job, e.g.
#   sbatch -c 4 --mem=16G -t 6:00:00 hf/upload_models.sh
set -euo pipefail
unset HF_HUB_OFFLINE
HF=${HF:-/scratch/as20424/environments/hf-cli/bin/hf}
C=${CKPT_ROOT:-/scratch/as20424/projects/pi_atlas/checkpoints}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/bellman_history_vfe.md" ] || HERE="${SLURM_SUBMIT_DIR:-$PWD}/hf"
NS=Hannibal52Barca
$HF auth whoami
while read -r repo cfg card; do
  R="$NS/$repo"
  $HF repos create "$R" --repo-type model --exist-ok
  $HF upload "$R" "$C/$cfg/v1/9999" . --include "params/**" --include "assets/**" --include "_CHECKPOINT_METADATA" \
    --commit-message "$cfg step 9999"
  $HF upload "$R" "$HERE/$card" README.md --commit-message "model card"
  echo "done $R"
done <<LIST
pi_atlas_bellman_history_vfe pi05_recap_sa_hist8_h30_bellman bellman_history_vfe.md
pi_atlas_bellman_history_vfe_spatial pi05_recap_sa_hist8_h30_bellman_target bellman_history_vfe_spatial.md
pi_atlas_recap_term_st_visual pi05_recap_sa_term_st recap_term_st_visual.md
pi_atlas_completion_classifier_visual pi05_recap_sa_pdone_td completion_classifier_visual.md
LIST
