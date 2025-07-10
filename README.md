# ⚽ Soccer Player Re-Identification System Using YOLO11

A computer vision system for tracking and re-identifying soccer players across different camera angles and within single video feeds using YOLOv11 and ByteTrack.

## 🎯 Project Overview

This system implements two main tasks:

1. **Cross-Camera Player Re-Identification**: Match players between broadcast and tactical camera feeds
2. **Single Feed Re-Identification**: Track players within a single video with persistent IDs

## 📁 Project Structure

```
📁 Football-Analysis-System-Using-YOLO11/
├── 📁 input_video/           # Input video files
├── 📁 output_videos/         # Generated annotated videos
├── 📁 trackers/              # Custom tracking implementation
├── 📁 utils/                 # Utility functions
├── 📁 tracker_stubs/         # Cached tracking data
├── 📁 model_link/            # Contains model download link
├── best.pt                   # Fine-tuned YOLO11 model (download required)
├── main.py                   # Main execution script
├── requirements.txt          # Project dependencies
└── README.md                 # Setup and usage instructions
```

## 🔧 Installation & Setup

### Prerequisites
- **Python 3.8 or higher**
- **8GB RAM minimum**
- **Git** installed on your system

### Step 1: Clone Repository
```bash
git clone https://github.com/Arinpatel18/Football_Analysis_yolov11model.git
cd Football-Analysis-System-Using-YOLO11
```

### Step 2: Create Virtual Environment
```bash
# Create virtual environment
python3 -m venv football_analysis_env

# Activate virtual environment
# On macOS/Linux:
source football_analysis_env/bin/activate

# On Windows:
football_analysis_env\Scripts\activate
```

### Step 3: Install Dependencies
```bash
# Upgrade pip first
pip install --upgrade pip

# Install required packages
pip install -r requirements.txt
```

### Step 4: Download Model File
📥 **Download the YOLO11 model**:
1. Open `model_link/model_download_link.txt` for the download link
2. Or directly access: [YOLO11 Model Download](https://drive.google.com/file/d/1keWYv4bwzMgcPSirAxfs1wKjgVnX1fbv/view?usp=share_link)
3. Download `best.pt` and place it in the project root directory

**File structure after download:**
```
Football-Analysis-System-Using-YOLO11/
├── best.pt                   ← Place downloaded model here
├── main.py
├── requirements.txt
└── ...
```

### Step 5: Verify Installation
```bash
# Test if all packages are installed correctly
python -c "import cv2, ultralytics, supervision; print('✅ All packages installed successfully!')"

# Check if model file exists
ls -la best.pt
```

> ⚠️ **Important**: The system will not work without the `best.pt` model file!

### 🎬 Add Input Videos
Place your input videos in the `input_video/` directory:
- For **Task 1**: `broadcast.mp4` and `tacticam.mp4`
- For **Task 2**: `15sec_input_720p.mp4`

## 🎮 Usage

### Run the System
```bash
python main.py
```

> **📋 Note**: Ensure the `best.pt` model file is loaded in the project root directory before running the system.

### Select Task
```
=== Soccer Player Re-Identification System ===

Available Tasks:
1. Cross-Camera Player Re-Identification (broadcast.mp4 + tacticam.mp4)
2. Single Feed Re-Identification (15sec_input_720p.mp4)

Select task (1 or 2): 
```

## 📋 Input Requirements

### Task 1: Cross-Camera Re-Identification
- `input_video/broadcast.mp4` - Broadcast camera view
- `input_video/tacticam.mp4` - Tactical camera view

### Task 2: Single Feed Re-Identification  
- `input_video/15sec_input_720p.mp4` - Single camera view

## 📊 Output

### Task 1 Outputs:
- `output_videos/broadcast_annotated.mp4`
- `output_videos/tacticam_annotated.mp4`

### Task 2 Output:
- `output_videos/single_feed_output.mp4`

## 🛠️ System Requirements

- **Python**: 3.8 or higher
- **Memory**: 8GB RAM minimum
- **Dependencies**: OpenCV, Ultralytics YOLO, Supervision, NumPy

## 🔍 Troubleshooting

### Common Issues:

1. **Virtual Environment Not Activated**
   ```bash
   # Make sure to activate your virtual environment first
   source football_analysis_env/bin/activate  # macOS/Linux
   # OR
   football_analysis_env\Scripts\activate     # Windows
   ```

2. **Import Errors**: Ensure virtual environment is activated and dependencies installed
   ```bash
   pip install -r requirements.txt
   ```

3. **Model Loading Issues**: Download `best.pt` from the link in `model_link/` directory
   ```bash
   # Check if model exists
   ls -la best.pt
   ```

4. **Video File Errors**: Check input video files exist in correct paths
   ```bash
   ls -la input_video/
   ```

5. **Permission Errors**: On macOS/Linux, you might need to install with:
   ```bash
   pip install --user -r requirements.txt
   ```

### Quick Verification:
```bash
# 1. Check Python version (should be 3.8+)
python --version

# 2. Verify virtual environment is active (should show env name in prompt)
which python

# 3. Test package imports
python -c "import cv2, ultralytics, supervision; print('✅ All packages working!')"

# 4. Check required files
ls -la best.pt input_video/
```

### Fresh Installation:
If you encounter persistent issues, try a clean installation:
```bash
# Remove existing virtual environment
rm -rf football_analysis_env

# Create new environment
python3 -m venv football_analysis_env
source football_analysis_env/bin/activate

# Reinstall dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

**⚽ Run `python main.py` to get started!**
