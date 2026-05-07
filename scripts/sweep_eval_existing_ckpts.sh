#!/bin/bash
# Closed-loop eval all interesting trained DP3 ckpts on episode_0008.
# Logs result mp4s + summary to /home/ap977/GRILL/new_project/DATA/eval_out/dp3/sweep_$(date +%Y%m%d_%H%M)/

set -uo pipefail
cd /home/ap977/GRILL/new_project
EP=DATA/pick_ball_pick_ball/episode_0008_20260504_202341
SCRIPT=VITRA3D/evaluation/closed_loop_dp3.py
OUTDIR=DATA/eval_out/dp3/sweep_$(date +%Y%m%d_%H%M)
mkdir -p "$OUTDIR"
SUMMARY="$OUTDIR/summary.txt"
echo "name,success,obj_to_bin_cm,ckpt_path" > "$SUMMARY"

ENV_PY=/home/ap977/anaconda3/envs/vitra/bin/python
export MUJOCO_GL=osmesa
DP3=/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy
OUTPUTS=$DP3/data/outputs

# Format: NAME|RUN_DIR|TRAIN_STRIDE|HEAD_CAM
RUNS=(
  # === OVERFITS (single ep, expect partial success) ===
  "overfit_v2_dp3|pick_ball_realpc_overfit_v2-dp3-overfit_v2_seed42|1|0"
  "overfit_v2_v1|pick_ball_realpc_overfit_v2-v1-overfit_v1_seed42|1|0"
  "overfit_v2_s5_v1|pick_ball_realpc_overfit_v2_s5-v1-overfit_v1_s5_seed42|5|0"
  "overfit_noise|pick_ball_realpc_overfit_noise-dp3-overfit_realpc_noise_seed42|1|0"

  # === 90-EP (in-distribution test) ===
  "ft_realpc_v2_dp3|pick_ball_realpc_v2-dp3-v1_v2_seed42|1|0"
  "ft_v1|pick_ball_realpc_v2-v1-v1_seed42|1|0"
  "ft_v1_s5|pick_ball_realpc_v2_s5-v1-v1_s5_seed42|5|0"
)

for entry in "${RUNS[@]}"; do
  IFS='|' read -r NAME RUN STRIDE HEAD_CAM <<< "$entry"
  CKPT=$OUTPUTS/$RUN/checkpoints/latest.ckpt
  if [[ ! -f "$CKPT" ]]; then
    echo "[skip] $NAME: no ckpt at $CKPT"
    echo "$NAME,SKIP,SKIP,$CKPT" >> "$SUMMARY"
    continue
  fi
  LOG=$OUTDIR/${NAME}.log
  MP4=$OUTDIR/${NAME}.mp4
  echo ""; echo "=== $NAME (stride=$STRIDE head_cam=$HEAD_CAM) ==="
  EXTRA=""
  [[ "$STRIDE" -ne 1 ]] && EXTRA="$EXTRA --train_stride $STRIDE"
  [[ "$HEAD_CAM" == "1" ]] && EXTRA="$EXTRA --use_head_cam"
  $ENV_PY -u "$SCRIPT" \
    --ckpt "$CKPT" \
    --xml_from_hdf5 ${EP}.xml \
    --init_from_hdf5 ${EP}.hdf5 \
    --match_camera_hdf5 ${EP}.hdf5 \
    --steps 800 \
    --n_pts 4096 \
    --log_every 100 \
    --out "$MP4" $EXTRA > "$LOG" 2>&1
  RC=$?
  FIN=$(grep -E "^\[FINAL\]" "$LOG" | tail -1)
  SUC=$(echo "$FIN" | grep -oE "ball_in_bin=(True|False)" | cut -d= -f2)
  BALL=$(echo "$FIN" | grep -oE "ball_xyz=\[[^\]]+\]" | head -1)
  BIN=$(echo "$FIN" | grep -oE "bin_xyz=\[[^\]]+\]" | head -1)
  # Distance using a quick python
  DIST=$($ENV_PY -c "
import re,numpy as np
m=re.search(r'ball_xyz=\[\s*([-\d.eE\s]+)\]',\"$FIN\")
n=re.search(r'bin_xyz=\[\s*([-\d.eE\s]+)\]',\"$FIN\")
if m and n:
    a=np.array([float(x) for x in m.group(1).split()])[:2]
    b=np.array([float(x) for x in n.group(1).split()])[:2]
    print(f'{float(np.linalg.norm(a-b))*100:.2f}')
else: print('NA')
" 2>/dev/null)
  echo "[$NAME] rc=$RC suc=$SUC obj_to_bin=${DIST}cm"
  echo "$NAME,$SUC,$DIST,$CKPT" >> "$SUMMARY"
done

echo ""
echo "=== SUMMARY ==="
cat "$SUMMARY"
echo "=== mp4s in: $OUTDIR ==="
