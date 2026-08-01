# ✅ New 100GB Storage Added

## Summary
User added 100GB extra storage to VM.

## New Disk Details:
```
Device: /dev/vdd
Mount: /data2
Filesystem: ext4
Size: 100GB
Used: 24KB
Available: 93GB free
Type: Likely PERSISTENT (standard volume, not ephemeral)
```

## Current Storage Layout:

### Persistent Storage (SAFE):
1. **Root disk:** `/dev/vda1` → `/` (100GB, 46GB free)
   - Training checkpoints: `/home/ubuntu/vlm-autonomous-mobility/outputs/`
   - Code and configs

2. **Data disk:** `/dev/vdc` → `/data` (100GB, 22GB free)
   - Has existing data (lingoqa folder)

3. **NEW Data disk:** `/dev/vdd` → `/data2` (100GB, 93GB free) ⭐
   - Empty and ready to use
   - **Perfect for datasets backup!**

### Ephemeral Storage (TEMPORARY - loses data on shutdown):
- `/dev/vdb` → `/ephemeral` (725GB, 625GB free)
- Currently contains:
  - Datasets: 21GB
  - Conda: 14GB

---

## ✅ Recommended Action (After Training):

Move datasets from ephemeral to /data2 for safety:

```bash
# Give ubuntu write access
sudo chown ubuntu:ubuntu /data2

# Copy datasets (after training completes)
cp -r /ephemeral/ubuntu/vlm_autonomous_mobility/ /data2/
cp -r /ephemeral/ubuntu/miniconda3/ /data2/

# Verify copy succeeded
ls -lh /data2/

# Update symlinks to point to /data2 instead of /ephemeral
rm ~/vlm_autonomous_mobility
ln -s /data2/vlm_autonomous_mobility ~/vlm_autonomous_mobility

rm ~/miniconda3
ln -s /data2/miniconda3 ~/miniconda3
```

---

## Benefits:

1. ✅ Datasets will be safe from VM hibernation/shutdown
2. ✅ 93GB free space (more than enough for 21GB datasets + 14GB conda)
3. ✅ Training checkpoints already safe on root disk
4. ✅ Can hibernate/shutdown VM without data loss

---

## Note:

**DO THIS AFTER TRAINING COMPLETES** (~8 hours remaining)

Current training is reading from /ephemeral which works fine while VM is running.
Moving files now could disrupt training.

**Updated:** $(date)
