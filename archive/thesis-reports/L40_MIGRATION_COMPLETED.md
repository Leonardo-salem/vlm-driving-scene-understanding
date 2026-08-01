# L40 VM Migration Completed - Continue Here

## What Happened

The L40 Claude Code instance crashed due to disk space issues. We resolved this and prepared everything for training.

## Disk Space Issue - RESOLVED ✅

**Problem:**
- Root partition (/dev/vda1) was 100% full (97GB used, 0GB free)
- Claude Code couldn't write files

**Solution:**
- Discovered large /ephemeral partition with 677GB free space
- Verified /ephemeral is safe to use (ext4 filesystem on /dev/vdb, not tmpfs)
- Moved all large files to /ephemeral
- Created symlinks to maintain path compatibility

**Result:**
```
Before:
/dev/vda1 (root):     97GB used,   0GB free (100% FULL) ❌
/dev/vdb (ephemeral): 28KB used, 677GB free

After:
/dev/vda1 (root):     45GB used,  52GB free (47% usage) ✅
/dev/vdb (ephemeral): 51GB used, 626GB free
```

## What Was Moved

All large directories moved to `/ephemeral/ubuntu/`:

1. **vlm-autonomous-mobility/** (17GB) - New repo with RMOT code
2. **vlm_autonomous_mobility/** (21GB) - Old repo with datasets
3. **miniconda3/** (15GB) - Conda environment

**Symlinks created:**
```bash
~/vlm-autonomous-mobility -> /ephemeral/ubuntu/vlm-autonomous-mobility
~/vlm_autonomous_mobility -> /ephemeral/ubuntu/vlm_autonomous_mobility
~/miniconda3 -> /ephemeral/ubuntu/miniconda3
```

This means all your existing paths still work! The repos appear to be in home directory but data is stored on /ephemeral.

## Dataset Locations on L40 VM

All datasets are in the **old repo** at `/ephemeral/ubuntu/vlm_autonomous_mobility/`:

```
/ephemeral/ubuntu/vlm_autonomous_mobility/
├── data_tracking_image_2/          # 15GB - KITTI IMAGES
│   ├── training/
│   │   └── image_2/
│   │       ├── 0000/ (154 images)
│   │       ├── 0001/ (447 images)
│   │       ├── 0002/ (233 images)
│   │       └── ... (21 sequences total)
│   └── testing/
├── refer-kitti-v2/
│   ├── expression/                  # 51MB - Text expressions
│   │   ├── train.json
│   │   └── val.json
│   └── labels_with_ids/             # 29MB - Bounding box labels
│       ├── train/
│       └── val/
├── data/                            # 1.7GB
└── data_talk2car/                   # 1.7GB
```

**Important:** The `refer-kitti-v2/` folder is only 79MB because it contains labels and expressions (text). The actual 15GB of images are in `data_tracking_image_2/`.

## ACTION REQUIRED: Update Dataset Paths

You need to update `config/data_paths.yaml` in the **new repo** (~/vlm-autonomous-mobility/tasks/rmot/) to point to the **old repo** datasets:

**Update to these paths:**
```yaml
refer_kitti:
  root: "/ephemeral/ubuntu/vlm_autonomous_mobility"
  images: "/ephemeral/ubuntu/vlm_autonomous_mobility/data_tracking_image_2/training/image_2"
  labels: "/ephemeral/ubuntu/vlm_autonomous_mobility/refer-kitti-v2/labels_with_ids"
  expressions: "/ephemeral/ubuntu/vlm_autonomous_mobility/refer-kitti-v2/expression"
```

**Or using symlink (also works):**
```yaml
refer_kitti:
  root: "/home/ubuntu/vlm_autonomous_mobility"
  images: "/home/ubuntu/vlm_autonomous_mobility/data_tracking_image_2/training/image_2"
  labels: "/home/ubuntu/vlm_autonomous_mobility/refer-kitti-v2/labels_with_ids"
  expressions: "/home/ubuntu/vlm_autonomous_mobility/refer-kitti-v2/expression"
```

## Training Configuration - Ready to Go

The L40-optimized config is already in the transfer package:

**Key settings:**
- Learning rate: 5e-4 (increased from 2e-4 - this was the bottleneck!)
- Batch size: 2 (increased from 1 - L40 has 3x more memory)
- Gradient accumulation: 4 (decreased from 8)
- Eval steps: 25 (increased from 50 for more frequent monitoring)

**Why these changes?**
- Previous training on A4000 was slow (0.43% success at step 200)
- Format is verified CORRECT (JSON format matches Qwen2.5-VL spec)
- Learning rate was too conservative
- L40's 48GB memory allows batch_size=2 for faster convergence

## Expected Timeline on L40

Total training: **~17 hours** (vs 104 hours on A4000)

**Checkpoints to watch:**
- Step 50 (~40 min): Loss should drop to ~3-4
- Step 100 (~1.3 hours): Success rate ~1-2%
- Step 300 (~4 hours): Success rate ~10-15%
- Step 1000 (~13 hours): Success rate ~70-80%

## Next Steps for L40 Claude Code

1. **Verify paths exist:**
   ```bash
   ls /ephemeral/ubuntu/vlm_autonomous_mobility/data_tracking_image_2/training/image_2/0000/
   # Should show 154 .png files
   ```

2. **Update config/data_paths.yaml** with paths above

3. **Test dataset loading:**
   ```python
   cd ~/vlm-autonomous-mobility/tasks/rmot
   python -c "from dataset import ReferKITTIDataset; ds = ReferKITTIDataset('train'); print(f'Loaded {len(ds)} samples'); print(ds[0])"
   # Should print 7438 training samples
   ```

4. **Start training:**
   ```bash
   cd ~/vlm-autonomous-mobility/tasks/rmot
   python train.py
   ```

5. **Monitor progress:**
   - Watch eval metrics every 25 steps
   - First checkpoint: step 50 (~40 minutes)

## Context Files to Read

Read these files from `~/rmot_l40_transfer/` for full context:

1. **START_HERE.md** - Entry point
2. **SESSION_CONTEXT.md** - Quick 1-minute overview
3. **HANDOFF_TO_CLAUDE.md** - Complete training history and format verification

## Key Info

- **Task:** Multi-object detection with Qwen2.5-VL-3B
- **Dataset:** Refer-KITTI-V2 (7,438 train, 2,315 val)
- **Previous progress:** Step 200 on A4000 (restarting fresh on L40 with better LR)
- **Format verified:** JSON output is correct for Qwen2.5-VL
- **Storage:** 626GB free on /ephemeral for checkpoints and outputs

## Summary

Everything is ready! Just need to:
1. Update config/data_paths.yaml with dataset paths
2. Test dataset loads
3. Start training

The disk space issue is solved, datasets are located, and configuration is optimized for L40. You have plenty of space (626GB) and the L40 will train 3.2x faster than the A4000.

**The previous Claude Code instance verified the format is correct and prepared these optimized settings specifically for L40.**

---

**Questions?** Check HANDOFF_TO_CLAUDE.md for detailed context on why learning rate was increased and why format is correct.
