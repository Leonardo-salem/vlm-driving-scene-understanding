# 🚀 READY TO TRAIN - Object Referral 77% AP50 Recovery

## ✅ **Everything is Set Up!**

### **Dataset Status:**
- ✅ **Images:** 11,959 total (8,349 train, 1,163 val, 2,447 test)
- ✅ **Commands:** All JSON files downloaded
- ✅ **Location:** `/data2/talk2car/` (93GB free space)
- ✅ **Config Updated:** `config/data_paths.yaml` pointing to correct paths

### **Environment Status:**
- ✅ **Conda:** Installed at `/home/ubuntu/miniconda3-persistent`
- ✅ **Environment:** `vlm-mobility` created
- ✅ **PyTorch:** 2.8.0 with CUDA 12.8
- ✅ **GPU:** NVIDIA L40 detected
- ✅ **Packages:** All required packages installed

### **Code Status:**
- ✅ **Repository:** Cloned from GitHub (main branch)
- ✅ **77% Config:** Exact settings recovered from git history
- ✅ **Training Script:** Ready at `/home/ubuntu/train_object_referral_77_percent.py`

---

## 📊 **Critical Settings for 77.85% AP50:**

```python
# THESE ARE THE EXACT SETTINGS THAT WORKED:
model_id = "Qwen/Qwen2.5-VL-7B-Instruct"  # NOT 3B!
num_train_epochs = 8                       # NOT 1 or 3!
learning_rate = 5e-5                       # NOT 2e-5 or 1e-3!
lora_r = 64                                # NOT 32!
lora_alpha = 128                          # NOT 64!
per_device_train_batch_size = 2
gradient_accumulation_steps = 4
```

---

## 🎯 **How to Start Training NOW:**

### **Option 1: Use the Recovery Script (Recommended)**
```bash
# Activate environment
source /home/ubuntu/miniconda3-persistent/bin/activate
conda activate vlm-mobility

# Navigate to repo
cd /home/ubuntu/vlm-autonomous-mobility

# Run training with exact 77% settings
python /home/ubuntu/train_object_referral_77_percent.py
```

### **Option 2: Manual Training**
```bash
# Activate environment
source /home/ubuntu/miniconda3-persistent/bin/activate
conda activate vlm-mobility

# Navigate to repo
cd /home/ubuntu/vlm-autonomous-mobility

# Edit tasks/object_referral/train.py to ensure these settings:
# - learning_rate = 5e-5
# - lora_r = 64
# - lora_alpha = 128
# - num_epochs = 8

# Run training
python -m tasks.object_referral.train
```

---

## ⏱️ **Expected Timeline:**

- **Training Duration:** ~10-12 hours for 8 epochs
- **Checkpoints:** Saved every 200 steps
- **Step 2200:** Where checkpoint-2200 would be (~6-7 hours into training)
- **Memory Usage:** ~35-40GB GPU memory

### **Progress Milestones:**
- **Epoch 1-2 (2-3 hours):** AP50 ~30-40%
- **Epoch 3-4 (4-6 hours):** AP50 ~50-60%
- **Epoch 5-6 (7-8 hours):** AP50 ~65-70%
- **Epoch 7-8 (10-12 hours):** AP50 ~75-78%

---

## 💾 **Monitoring & Backup:**

### **Monitor Training:**
```bash
# Watch GPU usage
watch -n 1 nvidia-smi

# Check training progress (in another terminal)
tail -f outputs/models/qwen25vl-talk2car-77percent/trainer_state.json
```

### **Backup Checkpoints (Important!):**
```bash
# After each epoch, backup to /data2
cp -r outputs/models/qwen25vl-talk2car-77percent/checkpoint-* /data2/backups/
```

---

## ⚠️ **Critical Reminders:**

1. **NEVER use /ephemeral** - everything goes to /home/ubuntu or /data2
2. **Use exact settings** - learning_rate=5e-5, lora_r=64, epochs=8
3. **Monitor GPU memory** - Should stay under 40GB
4. **Backup regularly** - Don't lose work again!

---

## 🔥 **VQA Checkpoints Also Available:**

Found in `/data/lingoqa/ckpts/qwen25vl_final_alllinear/`:
- checkpoint-1700
- checkpoint-1800
- checkpoint-1900

These can be tested with VQA tasks later.

---

## 🆘 **If Training Fails:**

### **Common Issues:**
1. **OOM Error:** Reduce batch_size from 2 to 1
2. **CUDA Error:** Check GPU with `nvidia-smi`
3. **Dataset Error:** Verify paths in config/data_paths.yaml
4. **Import Error:** Make sure you're in the repo directory

---

## ✅ **Checklist Before Starting:**

- [ ] Environment activated: `conda activate vlm-mobility`
- [ ] In correct directory: `/home/ubuntu/vlm-autonomous-mobility`
- [ ] GPU available: `nvidia-smi` shows L40
- [ ] Enough disk space: `df -h /home/ubuntu`
- [ ] Ready for 10-12 hours of training

---

## 🎉 **READY TO GO!**

The dataset is loaded, environment is set up, and we have the exact configuration that achieved 77.85% AP50.

**Just run the training script and let it train for 10-12 hours!**

---

**Generated:** October 22, 2025
**Dataset:** Talk2Car (11,959 images)
**Target:** 77.85% AP50
**Estimated Time:** 10-12 hours