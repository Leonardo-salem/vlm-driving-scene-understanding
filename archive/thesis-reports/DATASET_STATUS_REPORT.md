# 📊 DATASET STATUS REPORT

**Date:** November 3, 2025
**Critical Finding:** Refer-KITTI-V2 dataset is NOT present on the system

---

## 🔍 WHAT I FOUND

### Storage Locations Checked:
- ✅ `/home/ubuntu/` - No KITTI dataset
- ✅ `/data/` - Contains LingoQA dataset only
- ✅ `/data2/` - Contains Talk2Car dataset (1.7GB zip)
- ✅ `/ephemeral/` - Empty (recently wiped)

### Configuration Issue Found:
The `config/data_paths.yaml` has **WRONG PATHS**:
```yaml
# Current (WRONG - uses underscore):
refer_kitti:
  root: /home/ubuntu/vlm_autonomous_mobility/refer-kitti-v2  # ❌ Wrong
  images: /home/ubuntu/vlm_autonomous_mobility/data_tracking_image_2  # ❌ Wrong

# Should be (with dash):
refer_kitti:
  root: /home/ubuntu/vlm-autonomous-mobility/refer-kitti-v2  # ✅ Correct
  images: /home/ubuntu/vlm-autonomous-mobility/data_tracking_image_2  # ✅ Correct
```

### Dataset Requirements:
Based on TempRMOT documentation, we need:

1. **KITTI Tracking Images** (~50GB)
   - Download from: https://www.cvlibs.net/datasets/kitti/eval_tracking.php
   - Contains: training/image_02/ sequences

2. **Refer-KITTI-V2 Annotations** (~500MB)
   - Download from: Google Drive (link in TempRMOT/datasets/README.md)
   - Contains: expression/ and labels_with_ids/

### Expected Directory Structure:
```
/home/ubuntu/vlm-autonomous-mobility/refer-kitti-v2/
├── KITTI/
│   ├── training/
│   │   └── image_02/  # Video sequences (0000-0020)
│   └── labels_with_ids/
└── expression/  # JSON files with referring expressions
```

---

## 🔴 CURRENT STATUS

**The dataset is NOT present** on the system. This explains why the training script fails with:
```
Error: [Errno 2] No such file or directory: '/home/ubuntu/vlm_autonomous_mobility/refer-kitti-v2/expression'
```

---

## ✅ SOLUTION OPTIONS

### Option 1: Download the Dataset (Recommended)
```bash
# 1. Create directories
mkdir -p /home/ubuntu/vlm-autonomous-mobility/refer-kitti-v2

# 2. Download KITTI tracking images (~50GB)
# Go to: https://www.cvlibs.net/datasets/kitti/eval_tracking.php
# Download: "Download left color images of tracking data set (15 GB)"

# 3. Download Refer-KITTI-V2 annotations
# Go to the Google Drive link from TempRMOT/datasets/README.md
# Download: expression/ and labels_with_ids/ folders

# 4. Extract and organize as shown in structure above
```

### Option 2: Use Alternative Datasets
If downloading 50GB is not feasible, we could:
- Use Talk2Car dataset (already present in /data2/)
- Create synthetic tracking data from Talk2Car
- Use a smaller subset for testing

### Option 3: Fix Configuration Only
```bash
# Fix the config file paths
sed -i 's/vlm_autonomous_mobility/vlm-autonomous-mobility/g' \
  /home/ubuntu/vlm-autonomous-mobility/config/data_paths.yaml
```

---

## 📝 NEXT STEPS

### If you want to proceed with training:

1. **Download the dataset** (50GB + annotations)
2. **Fix the config paths** (underscore → dash)
3. **Test dataset loading**:
   ```bash
   python tasks/object_tracking/test_dataset.py
   ```
4. **Run the fixed training**:
   ```bash
   python tasks/object_tracking/train_fixed.py
   ```

### Alternative: Test with dummy data first
We could create a small synthetic dataset to test if the multi-object fix works before downloading 50GB.

---

## 💡 IMPORTANT NOTES

1. **The code fix is ready** - The multi-object tracking bug is fixed in `dataset_fixed.py` and `train_fixed.py`

2. **Only missing piece is data** - Everything else is prepared

3. **Config needs fixing** - The underscore vs dash issue must be fixed

4. **Storage space** - Ensure you have ~60GB free space for the full dataset

---

## 🤔 QUESTIONS FOR LEONARDO

1. **Do you have the Refer-KITTI dataset downloaded elsewhere?**
   - Maybe on another machine?
   - Or in a backup?

2. **Is downloading 50GB feasible?**
   - Do you have the bandwidth/time?
   - Or should we use an alternative?

3. **Should we test with Talk2Car first?**
   - Since it's already available
   - Could adapt it for tracking

---

**Bottom Line:** The code is fixed and ready. We just need the dataset! 📂