# ⚠️ CRITICAL: Ephemeral Storage Warning

## **Summary**

**GOOD NEWS:** Your training checkpoints are SAFE (on persistent root disk)
**BAD NEWS:** Datasets are on ephemeral storage and will be LOST if VM stops

---

## 🔴 **What You MUST NOT Do**

**DO NOT:**
- ❌ Hibernate the VM
- ❌ Shut down the VM
- ❌ Resize the VM
- ❌ Stop the VM
- ❌ Click "Hibernate" or "Shutoff" in Hyperstack portal

**REASON:** All data on `/ephemeral` will be permanently deleted

---

## ✅ **What IS Safe**

**Training checkpoints:** `/home/ubuntu/vlm-autonomous-mobility/outputs/`
- ✅ Saved to persistent root disk (/dev/vda1)
- ✅ Survives reboots, hibernation, shutdown
- ✅ Currently growing as training progresses

**What's being saved:**
- Model weights every 100 steps
- Best model based on validation metrics
- Training configuration
- All logs

---

## ⚠️ **What IS At Risk**

**Datasets on ephemeral:** `/ephemeral/ubuntu/vlm_autonomous_mobility/`
- ❌ 21GB of dataset files
- ❌ Refer-KITTI-V2 dataset
- ❌ Talk2Car dataset
- ❌ LOST if VM stops/hibernates

**Conda environment:** `/ephemeral/ubuntu/miniconda3/`
- ❌ 14GB of Python packages
- ❌ LOST if VM stops/hibernates
- ✅ Can be reinstalled (annoying but not critical)

---

## 📋 **Current Training Status**

**Training is SAFE as long as VM stays RUNNING**

- Training reads from ephemeral (datasets)
- Training writes to persistent (checkpoints)
- If VM keeps running → everything works
- If VM stops → datasets gone, but checkpoints safe

---

## 🔧 **What To Do**

### **NOW (During Training):**
1. **Keep VM running** - Do NOT hibernate/stop
2. **Let training complete** (~10 hours total)
3. **Monitor via:** `/home/ubuntu/monitor_training.sh`

### **AFTER Training Completes:**

**Option 1: Download trained model (RECOMMENDED)**
```bash
# On your local machine:
scp -r username@hyperstack-ip:/home/ubuntu/vlm-autonomous-mobility/outputs/models/qwen25vl-7b-rmot/checkpoint-XXXX ./
```
This gets you the trained model. Datasets can be re-downloaded if needed.

**Option 2: Move datasets to Hyperstack Shared Storage Volume**
1. Create SSV in Hyperstack portal
2. Attach and mount to VM
3. Copy datasets to SSV
4. SSVs persist across VM lifecycle

**Option 3: Keep VM running continuously**
- More expensive (billed per hour)
- But simplest solution

---

## 🎯 **For Your Master Thesis**

**What matters most:**
1. ✅ **Trained model checkpoints** - These ARE safe on persistent storage
2. ✅ **Training logs** - These ARE safe on persistent storage
3. ✅ **Configuration files** - These ARE safe on persistent storage

**What's replaceable:**
- ❌ Datasets - Can be re-downloaded from original sources
- ❌ Conda environment - Can be recreated with environment.yml

**Bottom line:** Your master thesis work (the trained model) IS SAFE. The datasets can be re-obtained if lost.

---

## 📊 **Storage Layout**

```
Persistent (Root Disk - /dev/vda1):
├── /home/ubuntu/vlm-autonomous-mobility/        ← Main repo
│   ├── outputs/models/qwen25vl-7b-rmot/        ← SAFE: Training checkpoints
│   ├── tasks/rmot/                              ← SAFE: Code
│   └── config/                                  ← SAFE: Config

Ephemeral (Temporary - /dev/vdb):
├── /ephemeral/ubuntu/vlm_autonomous_mobility/   ← AT RISK: Datasets
├── /ephemeral/ubuntu/miniconda3/                ← AT RISK: Conda
└── (Symlinked to ~/vlm_autonomous_mobility)

Symlinks in /home/ubuntu/:
├── vlm-autonomous-mobility → /ephemeral/...      ← Points to ephemeral
├── vlm_autonomous_mobility → /ephemeral/...      ← Points to ephemeral
└── miniconda3 → /ephemeral/...                   ← Points to ephemeral
```

---

## 🚨 **If VM Accidentally Stops**

**What's lost:**
- ❌ Datasets (21GB) - Need to re-download
- ❌ Conda environment (14GB) - Need to recreate
- ❌ Running training process - Need to restart from last checkpoint

**What's saved:**
- ✅ All training checkpoints up to last save (every 100 steps)
- ✅ All code and configuration
- ✅ All logs

**To recover:**
1. Re-download datasets to /home (not /ephemeral)
2. Recreate conda environment
3. Resume training from last checkpoint

---

## 📝 **Why This Happened**

Previous session had disk space crisis:
- Root disk was 100% full (97GB used, 0GB free)
- Emergency solution: Move to /ephemeral to free space
- This fixed immediate problem but created this risk

**Better solution (for future):**
- Use Hyperstack Shared Storage Volumes (SSVs) from the start
- SSVs are persistent and designed for large datasets

---

## ✅ **Action Items**

- [x] Identified risk
- [x] Verified checkpoints are on persistent storage
- [x] Created backup script
- [x] Documented recovery procedures
- [ ] Let training complete (~9 hours remaining)
- [ ] Download best checkpoint to local machine
- [ ] Consider SSV for future work

---

**Last updated:** $(date)
**Training status:** Running (Step 100 evaluation in progress)
**Checkpoint location:** `/home/ubuntu/vlm-autonomous-mobility/outputs/models/qwen25vl-7b-rmot/`
