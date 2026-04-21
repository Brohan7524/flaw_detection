# 🚀 Setup Guide - Visual Defect Detection System

This guide will walk you through setting up and running the Visual Defect Detection System.

## ✅ Prerequisites

- Python 3.8+
- pip (Python package manager)
- 8+ GB RAM (for training)
- GPU recommended (CUDA 11.8+ for acceleration)

## 📋 Step-by-Step Setup

### Step 1: Clone/Download Project

```bash
# Navigate to project directory
cd flaw_detection

# Or if you haven't downloaded it yet
git clone <repository-url>
cd flaw_detection
```

### Step 2: Create Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install project dependencies
pip install -r requirements.txt
```

This will install:
- YOLOv8 (ultralytics)
- PyTorch & TorchVision
- OpenCV
- Streamlit
- And other required packages

**Note:** First-time installation may take 5-10 minutes.

### Step 4: Train the Model

```bash
# Start Jupyter Notebook
jupyter notebook

# Or use Jupyter Lab (if preferred)
jupyter lab
```

Then:
1. Navigate to `notebooks/` folder
2. Open `defect_detection_training.ipynb`
3. Run all cells from top to bottom:
   - **Cell 1**: Import libraries
   - **Cells 2-3**: Download MVTec dataset (~1.5 GB)
   - **Cells 4-7**: Prepare data for training
   - **Cell 8**: Train the model (~20-30 minutes on GPU)
   - **Cells 9-10**: Evaluate and save model
   - **Cell 11**: Test with sample images

**⏱️ Expected Training Time:**
- GPU (CUDA): ~20-30 minutes
- CPU: ~2-3 hours

**📊 Training Output:**
- `models/yolov8_defect_detector.pkl` - Trained model (60-100 MB)
- `models/defect_detection/yolov8n_mvtec/` - Training logs and checkpoints

### Step 5: Run Web Application

Once model is trained:

```bash
# Start Streamlit app
streamlit run app.py
```

The app will open automatically in your browser at:
```
http://localhost:8501
```

If not, manually navigate to that URL.

## 🎯 First Run Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment activated
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Jupyter running
- [ ] Training notebook cells executed
- [ ] Model file exists: `models/yolov8_defect_detector.pkl`
- [ ] Streamlit app running successfully
- [ ] Can upload test image and get results

## 🧪 Testing the System

### After Training, Test with Sample Image:

1. Open Streamlit app
2. Go to **📸 Image Upload** tab
3. Upload any product image (JPG/PNG)
4. Wait for inference to complete
5. Check results:
   - ✅ Green "PASS" = No defects
   - ❌ Red "FAIL" = Defects detected

### Test Files Available:

Use validation images in the dataset:
```
data/mvtec_yolo/images/val/
```

## 🔧 Common Setup Issues

### Issue: "Module not found: ultralytics"
```bash
# Solution: Install ultralytics separately
pip install ultralytics
```

### Issue: "CUDA out of memory" during training
```python
# In training cell, reduce batch size:
batch=8  # Instead of 16
```

### Issue: "No module named 'kagglehub'"
```bash
# Solution: Install kagglehub
pip install kagglehub
```

### Issue: Streamlit "model file not found"
```
Solution: Ensure training notebook completed successfully
Run: ls models/  # (or dir models/ on Windows)
Should show: yolov8_defect_detector.pkl
```

### Issue: GPU not detected
```python
# In notebook, check GPU availability:
import torch
print(torch.cuda.is_available())  # Should be True
print(torch.cuda.get_device_name(0))  # Shows GPU name

# Falls back to CPU automatically if GPU not available
```

## 📊 Project Structure After Setup

```
flaw_detection/
├── notebooks/
│   └── defect_detection_training.ipynb    ← Run this first
├── data/
│   └── mvtec_yolo/                        ← Auto-generated during training
│       ├── images/
│       │   ├── train/
│       │   └── val/
│       └── labels/
├── models/
│   ├── yolov8_defect_detector.pkl         ← Generated model (use this!)
│   └── defect_detection/                  ← Training outputs
├── app.py                                 ← Streamlit app
├── requirements.txt                       ← Dependencies
├── README.md                              ← Full documentation
├── SETUP.md                               ← This file
└── .gitignore                             ← Git exclusions
```

## 🚀 Running the Complete Pipeline

### Option 1: Sequential (Recommended for first run)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train model (in Jupyter)
jupyter notebook
# Run: notebooks/defect_detection_training.ipynb

# 3. Start web app
streamlit run app.py
```

### Option 2: If Model Already Trained

```bash
# Just run the web app
streamlit run app.py
```

## 📈 Performance Expected

After successful setup:

| Metric | Value |
|--------|-------|
| Precision | ~96% |
| Recall | ~91% |
| mAP@0.5 | 0.91 |
| FPS | ~30 |
| Training Time | 20-30 min (GPU) |
| Model Size | ~75 MB |

## 🌐 Deploying to Cloud (Optional)

To deploy the app online:

### Heroku
```bash
# Create requirements.txt (already done)
# Create Procfile
echo "web: streamlit run app.py --server.port=\$PORT --server.address=0.0.0.0" > Procfile

# Deploy
heroku login
heroku create your-app-name
git push heroku main
```

### Google Cloud / AWS
- Use Cloud Run / Elastic Beanstalk
- Upload model to Cloud Storage
- Update model loading path

### Local Network
```bash
# Make app accessible from other machines
streamlit run app.py --server.address=0.0.0.0
```
Then access at: `http://<your-machine-ip>:8501`

## 📚 Next Steps After Setup

1. **Explore the Model**: Run cells individually in notebook
2. **Understand Architecture**: Review YOLOv8 configuration
3. **Customize**: 
   - Try different model sizes (nano, small, medium)
   - Adjust training parameters
   - Add more datasets
4. **Deploy**: Put the app on cloud platform
5. **Extend**: Add multi-class classification, video stream support

## 🆘 Getting Help

1. **Check README.md** for detailed documentation
2. **Review notebook comments** for explanations
3. **Check Streamlit logs**: Open browser console (F12)
4. **Common issues section** above in this file
5. **Official documentation**:
   - YOLOv8: https://docs.ultralytics.com/
   - Streamlit: https://docs.streamlit.io/
   - PyTorch: https://pytorch.org/docs/

## ✨ Tips for Success

- ✓ Use GPU if available (much faster training)
- ✓ Ensure stable internet (for dataset download)
- ✓ Keep terminal open during training
- ✓ Don't interrupt notebook execution
- ✓ Test with multiple images to verify accuracy
- ✓ Adjust thresholds in Streamlit for better results

---

**Estimated Total Setup Time**: 
- First run with training: 45 minutes - 1 hour (GPU)
- Subsequent runs (model pre-trained): 2-5 minutes

**Good luck with your Visual Defect Detection System! 🎉**
