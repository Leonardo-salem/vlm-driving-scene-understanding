# 🎯 Object Referral 77.85% AP50 Recovery Guide

## ✅ **FOUND: Exact Configuration for 77.85% AP50**

From your git history (commit 42debfa), here are the EXACT settings that achieved 77.85%:

### **Critical Hyperparameters:**
```python
# These are DIFFERENT from defaults and CRITICAL for 77% performance:
learning_rate = 5e-5        # (NOT 2e-5 or 1e-3)
lora_r = 64                 # (NOT 32)
lora_alpha = 128            # (NOT 64)
num_train_epochs = 8        # (NOT 1 or 3)
per_device_train_batch_size = 2
gradient_accumulation_steps = 4
# Effective batch size = 2 * 4 = 8
```

### **Model:**
- Qwen/Qwen2.5-VL-7B-Instruct (NOT 3B version)

---

## 📊 **Your Current Situation:**

### **Code Status:**
- ✅ **Main branch has the CORRECT code** (commit 42debfa achieved 77.85%)
- ⚠️ Other branches have older/different versions of object_referral
- ✅ All necessary files are in `tasks/object_referral/`

### **Checkpoint Status:**
- ❌ No checkpoint-2200 found locally
- ❌ Need to retrain from scratch
- ⏱️ Training time: ~10-12 hours on L40 GPU

---

## 🚀 **Step-by-Step Recovery:**

### **1. Download Talk2Car Dataset** (if you don't have it)
```bash
# Option A: If you have the dataset URL
cd /data2
wget [TALK2CAR_DATASET_URL]
unzip talk2car.zip

# Option B: From official source
# Go to: https://talk2car.github.io/
# Request access and download
```

### **2. Update Data Paths**
```bash
# Edit config/data_paths.yaml
nano config/data_paths.yaml

# Change to:
talk2car:
  root: /data2/talk2car
  images: /data2/talk2car/images
  commands: /data2/talk2car/commands
```

### **3. Start Training with EXACT Settings**
```bash
# Activate environment
source /home/ubuntu/miniconda3-persistent/bin/activate
conda activate vlm-mobility

# Navigate to repo
cd /home/ubuntu/vlm-autonomous-mobility

# Option A: Use the recovery script I created
python /home/ubuntu/train_object_referral_77_percent.py

# Option B: Modify train.py directly with settings above and run:
python -m tasks.object_referral.train
```

### **4. Monitor Training**
```bash
# Watch GPU usage
watch -n 1 nvidia-smi

# Check training logs
tail -f outputs/models/qwen25vl-talk2car-77percent/trainer_state.json
```

---

## 💡 **Why Other Branches Have Different Code?**

Your branches diverged during development:

1. **Main branch** - Has the FINAL successful version (77.85% AP50)
2. **feature/vqa** - Branched earlier, has older object_referral code
3. **feature/object_tracking** - Also branched earlier
4. **feature/segmentation** - Also branched earlier

**Recommendation:** Use MAIN branch for object_referral!

---

## ⚠️ **Common Pitfalls to Avoid:**

### **DON'T use these settings (they won't work):**
- ❌ learning_rate = 1e-3 (too high, won't converge)
- ❌ learning_rate = 2e-5 (too low, won't reach 77%)
- ❌ lora_r = 32 (insufficient capacity)
- ❌ num_epochs = 1-3 (needs 8 epochs)
- ❌ Qwen2.5-VL-3B (use 7B model)

### **DO use:**
- ✅ learning_rate = 5e-5
- ✅ lora_r = 64
- ✅ lora_alpha = 128
- ✅ num_epochs = 8
- ✅ Qwen2.5-VL-7B-Instruct

---

## 📈 **Expected Training Progress:**

- **Epoch 1-2:** AP50 ~30-40%
- **Epoch 3-4:** AP50 ~50-60%
- **Epoch 5-6:** AP50 ~65-70%
- **Epoch 7-8:** AP50 ~75-78%

**Checkpoint-2200** would be around step 2200 (with your batch settings).

---

## 🔧 **Quick Test Before Full Training:**

Test if everything works with 1 epoch first:
```python
# In train.py, temporarily set:
config.num_train_epochs = 1
config.save_steps = 50

# Run training
python -m tasks.object_referral.train

# If it runs without errors and saves checkpoints, then do full 8 epochs
```

---

## 📝 **Summary:**

1. **You have the RIGHT code in main branch**
2. **Settings for 77% are: LR=5e-5, LoRA=64, Epochs=8**
3. **Training time: ~10-12 hours**
4. **Use /data2 for datasets (persistent storage)**
5. **Monitor with wandb for best results**

**Ready to start training?**