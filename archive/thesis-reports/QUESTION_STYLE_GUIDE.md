# 📝 Question Style Guide for New Sequences Demo

## 🎯 Overview

Your CSV has 3 task types, each using a different trained model:

| Task Type | Checkpoint | Score | Purpose |
|-----------|-----------|-------|---------|
| `vqa_scenery` | LingoQA Scenery checkpoint-400 | 51.4% | Questions about environment, objects, scene description |
| `vqa_action` | LingoQA Action checkpoint-800 | 49.2% | Questions about driving decisions, safety, maneuvers |
| `talk2car` | Talk2Car checkpoint-1600 | 78.26% AP@50 | Object referral with bounding boxes (JSON format) |

---

## 📊 LingoQA Scenery Questions (`vqa_scenery`)

### **Question Categories:**

**1. Environment & Weather:**
- "What is the weather like?"
- "What are the lighting conditions?"
- "What is the time of day?"
- "Is it raining or dry?"

**2. Road & Infrastructure:**
- "What type of road is visible?"
- "How many lanes are there?"
- "What is the road surface condition?"
- "Is this a highway or city street?"

**3. Scene Description:**
- "What objects are visible in the scene?"
- "Is this an urban or rural area?"
- "What type of environment is this?"
- "Describe the surrounding area."

**4. Traffic Elements:**
- "Are there any traffic signs visible?"
- "How many vehicles are in the scene?"
- "Are there any pedestrians or cyclists?"
- "What is the traffic density?"

**5. Object Counting (Simple):**
- "How many cars are visible?"
- "How many traffic lights can be seen?"
- "Are there any buildings?"

### **Style Guidelines:**
✅ **DO:** Ask about what's visible, environmental conditions, static scene elements
✅ **DO:** Use simple, direct questions
✅ **DO:** Ask about objects, weather, road type, infrastructure
❌ **DON'T:** Ask what the driver should do (that's Action)
❌ **DON'T:** Ask about future predictions or decisions

---

## 🚗 LingoQA Action Questions (`vqa_action`)

### **Question Categories:**

**1. Driving Decisions:**
- "What should the driver do next?"
- "What is the appropriate driving action?"
- "Should the vehicle accelerate or brake?"
- "Should the driver yield or continue?"

**2. Safety Assessment:**
- "Is it safe to proceed?"
- "Is it safe to turn left?"
- "Can the driver change lanes?"
- "Is there any danger ahead?"

**3. Maneuvers:**
- "Is the vehicle turning or going straight?"
- "What maneuver is the driver performing?"
- "Is the car stopping or moving?"
- "What direction is the vehicle heading?"

**4. Traffic Situation:**
- "What is the traffic situation?"
- "Should the driver stop at the intersection?"
- "Is the traffic light red or green?"
- "What action does the traffic light indicate?"

**5. Behavioral Reasoning:**
- "Why should the driver slow down?"
- "What is the reason for stopping?"
- "What hazard requires attention?"

### **Style Guidelines:**
✅ **DO:** Ask about actions, decisions, safety, what to do
✅ **DO:** Use "should", "what action", "is it safe"
✅ **DO:** Ask about driver behavior and maneuvers
❌ **DON'T:** Ask purely descriptive questions (that's Scenery)
❌ **DON'T:** Mix with scene description

---

## 🎯 Talk2Car Object Referral (`talk2car`)

### **Command Patterns:**

**1. Vehicle References:**
- "the car on the left"
- "the vehicle in front"
- "the red car ahead"
- "the bus on the left lane"
- "the truck on the right side"
- "the white van behind"

**2. Traffic Signs:**
- "the traffic sign ahead"
- "the stop sign on the right side"
- "the speed limit sign"
- "the yield sign"
- "the no parking sign on the left"

**3. Traffic Lights:**
- "the traffic light above"
- "the red light ahead"
- "the signal at the intersection"

**4. Pedestrians:**
- "the pedestrian on the right"
- "the person crossing"
- "the cyclist on the left"
- "the person waiting"

**5. Infrastructure:**
- "the building on the left"
- "the tree on the right side"
- "the pole ahead"
- "the barrier on the right"

### **Style Guidelines:**
✅ **DO:** Use natural language: "the X on the Y", "X ahead", "X on the Z side"
✅ **DO:** Specify location: left, right, ahead, behind, above
✅ **DO:** Include color when distinctive: "the red car", "the white van"
✅ **DO:** Keep it short and specific (3-6 words)
❌ **DON'T:** Ask questions - just state the object
❌ **DON'T:** Be too vague: "the thing over there"
❌ **DON'T:** Reference multiple objects: "the car and the sign"

---

## 📏 CSV Structure Explained

### For VQA (Scenery & Action):
```csv
sequence_id,task_type,question_or_command,image_0,image_1,image_2,image_3
sequence_001,vqa_scenery,What is the weather like?,/path/frame_0.jpg,/path/frame_1.jpg,/path/frame_2.jpg,/path/frame_3.jpg
```
- **All 4 images** are used (temporal context)
- Model sees the sequence to answer the question

### For Talk2Car:
```csv
sequence_id,task_type,question_or_command,image_0,image_1,image_2,image_3
sequence_001,talk2car,the car on the left,/path/frame_2.jpg,,,
```
- **Only 1 image** is used (single frame)
- Leave other image columns empty
- Model draws bounding box on that specific frame

---

## 🔄 Your Workflow

### Step 1: Organize Images
```
/home/ubuntu/demo_sequences/
├── sequence_001/
│   ├── frame_0.jpg
│   ├── frame_1.jpg
│   ├── frame_2.jpg
│   └── frame_3.jpg
├── sequence_002/
│   └── ... (4 frames)
├── sequence_003/
│   └── ... (4 frames)
└── sequence_004/
    └── ... (4 frames)
```

### Step 2: Update CSV
1. Open `/home/ubuntu/new_sequences_demo.csv`
2. Update image paths if your location is different
3. **Customize questions** based on what's actually in your images:
   - If you see rain → "What is the weather like?"
   - If there's a red car → "the red car on the left"
   - If driver is turning → "Is the vehicle turning or going straight?"

### Step 3: Run Inference
```bash
python inference_new_sequences.py --input new_sequences_demo.csv --output results/
```

### Step 4: Review Results
Open `results/demo_report.html` to see all predictions with visualizations!

---

## ✨ Examples Per Sequence Type

### Urban Intersection (dense traffic):
```csv
sequence_001,vqa_scenery,How many vehicles are in the scene?,paths...
sequence_001,vqa_scenery,Are there any traffic lights visible?,paths...
sequence_001,vqa_action,Should the driver yield or continue?,paths...
sequence_001,vqa_action,Is it safe to turn left?,paths...
sequence_001,talk2car,the sedan on the left lane,/path/frame_2.jpg
sequence_001,talk2car,the traffic light ahead,/path/frame_3.jpg
```

### Highway (high speed):
```csv
sequence_002,vqa_scenery,What type of road is this?,paths...
sequence_002,vqa_scenery,How many lanes are visible?,paths...
sequence_002,vqa_action,Should the vehicle accelerate or maintain speed?,paths...
sequence_002,vqa_action,Is it safe to change lanes?,paths...
sequence_002,talk2car,the truck in front,/path/frame_1.jpg
sequence_002,talk2car,the road sign on the right,/path/frame_3.jpg
```

### Parking/Slow Speed:
```csv
sequence_003,vqa_scenery,What is the environment type?,paths...
sequence_003,vqa_scenery,Are there any pedestrians?,paths...
sequence_003,vqa_action,Should the driver stop or proceed slowly?,paths...
sequence_003,vqa_action,What is the appropriate action?,paths...
sequence_003,talk2car,the parked car on the right,/path/frame_2.jpg
sequence_003,talk2car,the pedestrian crossing,/path/frame_4.jpg
```

### Night/Poor Visibility:
```csv
sequence_004,vqa_scenery,What are the lighting conditions?,paths...
sequence_004,vqa_scenery,What is the time of day?,paths...
sequence_004,vqa_action,Should the driver reduce speed?,paths...
sequence_004,vqa_action,What is the visibility like?,paths...
sequence_004,talk2car,the vehicle with headlights on,/path/frame_1.jpg
sequence_004,talk2car,the street lamp on the left,/path/frame_3.jpg
```

---

## 🎯 Quality Checklist

Before running inference, verify:

- [ ] All image paths exist and are correct
- [ ] Each sequence has exactly 4 frames named `frame_0.jpg` to `frame_3.jpg`
- [ ] VQA questions use all 4 image paths
- [ ] Talk2Car commands use only 1 image path (others empty)
- [ ] Questions match your actual scenario content
- [ ] Task types are correct: `vqa_scenery`, `vqa_action`, `talk2car`
- [ ] Questions are in the proper style (see examples above)

---

## 💡 Tips

1. **Mix question types** - Don't ask only one type per sequence
2. **Be specific** - "What color is the car?" not "What do you see?"
3. **Match your images** - If no pedestrians visible, don't ask about them
4. **For Talk2Car** - Pick objects that are clear and distinctive
5. **Test diverse scenarios** - Urban, highway, parking, different times of day

---

Ready to customize your CSV! 🚀
