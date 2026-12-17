#!/bin/bash
set -u
export PYTHONUNBUFFERED=1

# Select a baked dataset profile without rebuilding the image.  Set
# DATASET_PROFILE before starting the Salad group; changing it on a running
# group would restart the replica and lose the training process.
PROFILE="${DATASET_PROFILE:-$(cat /app/selected-profile.txt)}"
export DATASET_PROFILE="$PROFILE"
export RUN_NAME="${RUN_NAME:-mokarate_klein4b_${PROFILE}}"
DATASET_DIR="/app/datasets/${PROFILE}"
MANIFEST="/app/manifests/${PROFILE}.json"
OUTPUT_DIR="/app/ai-toolkit/output"
export OUTPUT_DIR

mkdir -p "$OUTPUT_DIR"

if [ ! -d "$DATASET_DIR" ] || [ ! -f "$MANIFEST" ]; then
  echo "unknown or unbaked DATASET_PROFILE: ${PROFILE}" | tee "$OUTPUT_DIR/train.log"
  echo "available profiles:" | tee -a "$OUTPUT_DIR/train.log"
  ls /app/datasets | tee -a "$OUTPUT_DIR/train.log"
  echo "exit=2" > "$OUTPUT_DIR/TRAINING_DONE"
  python3 -u /app/server.py &
  sleep infinity
fi

python3 /app/render_config.py \
  --template /app/config.template.yml \
  --manifest "$MANIFEST" \
  --dataset-dir "$DATASET_DIR" \
  --output /app/config.yml \
  --run-name "$RUN_NAME" \
  --steps "${TRAIN_STEPS:-2000}" \
  --rank "${LORA_RANK:-32}" \
  --alpha "${LORA_ALPHA:-32}" \
  --learning-rate "${LEARNING_RATE:-1e-4}" \
  --save-every "${SAVE_EVERY:-250}" \
  > "$OUTPUT_DIR/render-config.log" 2>&1
RENDER_EXIT=$?
if [ "$RENDER_EXIT" -ne 0 ]; then
  cat "$OUTPUT_DIR/render-config.log" > "$OUTPUT_DIR/train.log"
  echo "exit=${RENDER_EXIT}" > "$OUTPUT_DIR/TRAINING_DONE"
  python3 -u /app/server.py &
  sleep infinity
fi

# Start the file server first so /ready passes and checkpoints can be
# harvested incrementally while ai-toolkit trains.
nohup python3 -u /app/server.py > /app/server.log 2>&1 &

if [ "${TRAINING_DRY_RUN:-0}" = "1" ]; then
  echo "dry run: config rendered for profile ${PROFILE}" > "$OUTPUT_DIR/train.log"
  echo "exit=0 dry_run=1" > "$OUTPUT_DIR/TRAINING_DONE"
  sleep infinity
fi

cd /app/ai-toolkit
python -u run.py /app/config.yml > "$OUTPUT_DIR/train.log" 2>&1
TRAIN_EXIT=$?
echo "exit=${TRAIN_EXIT}" > "$OUTPUT_DIR/TRAINING_DONE"

# Keep serving checkpoints until the operator stops the group and verifies
# that billing has stopped.
sleep infinity
