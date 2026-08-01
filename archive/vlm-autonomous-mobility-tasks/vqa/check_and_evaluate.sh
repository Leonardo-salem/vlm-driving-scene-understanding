#!/bin/bash
# Check training status and run evaluation if complete
# Usage: ./check_and_evaluate.sh

MODEL_DIR="/extra-volume-300gb/models/qwen25vl-3b-lingoqa-fast"
SCRIPT_DIR="/home/ubuntu/vlm-autonomous-mobility/tasks/vqa"

echo "=========================================="
echo "VQA Training Status Check"
echo "=========================================="
echo ""

# Check if training is running
if pgrep -f "train_3b_fast.py" > /dev/null; then
    echo "Status: TRAINING IN PROGRESS"
    echo ""

    # Show progress
    PROGRESS=$(grep -oE "[0-9]+%\|" "$MODEL_DIR/training.log" 2>/dev/null | tail -1 | tr -d '|')
    echo "Progress: $PROGRESS"

    # Show checkpoints
    echo ""
    echo "Existing checkpoints:"
    ls -d "$MODEL_DIR"/checkpoint-* 2>/dev/null | xargs -n1 basename

    # Show GPU usage
    echo ""
    echo "GPU Memory: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"

    echo ""
    echo "Evaluation will run automatically when training completes."
    echo "Re-run this script later to check again."
else
    echo "Status: TRAINING COMPLETE (or not running)"
    echo ""

    # Check for final checkpoint
    if [ -d "$MODEL_DIR/checkpoint-2000" ]; then
        echo "Final checkpoint (2000) exists!"
    else
        echo "Warning: Final checkpoint-2000 not found"
        echo "Available checkpoints:"
        ls -d "$MODEL_DIR"/checkpoint-* 2>/dev/null | xargs -n1 basename
    fi

    # Ask to run evaluation
    echo ""
    read -p "Run evaluation now? (y/n): " answer
    if [ "$answer" = "y" ] || [ "$answer" = "Y" ]; then
        echo ""
        echo "Starting evaluation..."
        cd "$SCRIPT_DIR"
        source /home/ubuntu/miniconda3-persistent/etc/profile.d/conda.sh
        conda activate vlm-mobility

        python auto_evaluate_checkpoints.py \
            --model_dir "$MODEL_DIR" \
            --output_dir "$MODEL_DIR/eval_results"

        echo ""
        echo "Evaluation complete! Results:"
        cat "$MODEL_DIR/eval_results/evaluation_results.json"
    else
        echo ""
        echo "To run evaluation manually:"
        echo "  cd $SCRIPT_DIR"
        echo "  python auto_evaluate_checkpoints.py \\"
        echo "    --model_dir $MODEL_DIR \\"
        echo "    --output_dir $MODEL_DIR/eval_results"
    fi
fi
