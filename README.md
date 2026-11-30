# 🖐️ Hand Gesture Recognition and Classification System

<p align="center">
  <strong>Intelligent Hand Gesture Recognition Using Machine Learning & Deep Learning</strong>
  <br>
  Static Gesture Classification · Dynamic Gesture Recognition · Image & Video Analysis
  <br><br>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/GUI-Tkinter-FFCA28?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Computer%20Vision-MediaPipe-0097A7?style=for-the-badge" />
  <img src="https://img.shields.io/badge/ML-scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/DL-TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Platform-Windows-0078D6?style=for-the-badge&logo=windows&logoColor=white" />
</p>

<p align="center">
  A feature-rich Windows desktop application that recognizes and classifies hand gestures from uploaded images and videos using MediaPipe hand landmarks, machine learning, and deep learning.
</p>

---

## 📌 Overview

The **AI-Based Hand Gesture Recognition and Classification System** is a Python desktop application designed to identify human hand gestures through computer vision and trained machine learning models.

The system extracts **21 hand landmarks using MediaPipe**, transforms them into meaningful numerical features, and uses trained classification models to recognize different hand gestures.

It supports both static and dynamic gesture recognition:

- **Static Recognition:** Identifies hand poses from uploaded images and individual video frames.
- **Dynamic Recognition:** Identifies hand movements such as waving and directional swipes from sequences of hand landmarks.

The application provides an interactive Tkinter interface with image recognition, video analysis, model training, evaluation, analytics, prediction history, and report generation.

<blockquote>
  <strong>Important — Training Required</strong>

  Prediction features require trained models. Run `python training_model.py` or use the Model Training page before attempting image or video predictions.

  The application can launch without trained models, but it will explain which models or training outputs are missing.
</blockquote>

---

## ✨ Key Features

### 🖐️ 1. Static Hand Gesture Recognition

Recognize 10 different hand gestures from uploaded images and video frames.

**Supported gestures:**

| No. | Gesture | Description |
|---:|---|---|
| 1 | Open Palm | All fingers extended |
| 2 | Closed Fist | Fingers folded into a fist |
| 3 | Thumbs Up | Thumb pointing upward |
| 4 | Thumbs Down | Thumb pointing downward |
| 5 | Peace Sign | Index and middle fingers extended |
| 6 | OK Sign | Thumb and index finger form a circle |
| 7 | Pointing | Index finger extended |
| 8 | Rock Sign | Index and little fingers extended |
| 9 | Three Fingers | Three fingers extended |
| 10 | Call Me | Thumb and little finger extended |

More gesture classes can be added through the `HAGRID_TO_GESTURE` configuration in `utils/config.py`.

### 🎬 2. Dynamic Gesture Recognition

Recognize gestures based on movement over time rather than a single hand pose.

**Supported dynamic gestures:**

- Waving
- Swipe Left
- Swipe Right
- Swipe Up
- Swipe Down

**Deep learning models:**
- LSTM
- 1D-CNN

The dynamic recognition engine processes sequences of hand landmarks to learn temporal movement patterns.

### 🖼️ 3. Image Recognition

Upload an image and automatically identify the hand gestures.

**Features:**
- Left-hand and right-hand recognition.
- Multiple-hand detection.
- 21-point hand landmark visualization.
- Hand bounding boxes.
- Handedness identification.
- Prediction confidence scores.
- Class probability distribution.
- Annotated image results.

### 🎥 4. Video Recognition

Analyze uploaded videos frame by frame.

**Features:**
- Video preview.
- Play and pause controls.
- Frame-by-frame processing.
- Hand tracking.
- Per-frame gesture prediction.
- Prediction confidence.
- Gesture transition detection.
- Gesture frequency analysis.
- Timestamp information.
- Annotated video export.
- Configurable frame skipping.
- Adjustable processing resolution.

### 🧠 5. Model Training Engine

The training engine is responsible for downloading datasets, extracting landmarks, training models, evaluating performance, and saving trained models.

The training pipeline includes:

1. Environment validation.
2. Dataset verification and download.
3. MediaPipe hand landmark extraction.
4. Subject-disjoint dataset splitting.
5. Feature engineering.
6. Model training.
7. Validation and evaluation.
8. Model selection.
9. Model saving and verification.
10. Training report generation.

**Available model families:**

- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Decision Tree
- Multi-Layer Perceptron (MLP)
- CNN
- MobileNetV2
- LSTM
- 1D-CNN

The classical models run on CPU. Deep learning models are optional and require TensorFlow.

### 📊 6. Model Evaluation

Evaluate trained models using Matplotlib and Seaborn.

- Model accuracy comparison.
- Precision, recall, and F1-score.
- Classification reports.
- Confusion matrices.
- Log-loss.
- Expected Calibration Error (ECE).
- Training and validation visualizations.

### 🗂️ 7. Prediction History

The application stores prediction records using SQLite.

**Features:**
- Save prediction history.
- Search previous predictions.
- Filter records.
- Sort prediction results.
- Delete selected records.
- Export prediction history.

### 📈 8. Analytics Dashboard

Monitor gesture recognition activity through visual analytics.

- Gesture frequency.
- Static gesture distribution.
- Dynamic gesture distribution.
- Prediction confidence analysis.
- Recognition activity.
- Historical prediction statistics.

### 📄 9. Reports

Generate reports for model training and prediction activities.

**Available export formats:**
- CSV using pandas.
- PDF using ReportLab.

Training outputs also include classification reports, confusion matrices, plots, CSV files, and training logs.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 / 3.12 | Core application development |
| Tkinter + ttk | Desktop graphical interface |
| Pillow | Image loading and display |
| OpenCV | Video processing and frame analysis |
| MediaPipe Hand Landmarker | 21-point hand landmark detection |
| scikit-learn | Classical machine learning |
| TensorFlow / Keras | Optional deep learning models |
| NumPy | Numerical computations |
| pandas | Dataset and report processing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |
| joblib | Model serialization |
| SQLite | Prediction history storage |
| ReportLab | PDF report generation |
| requests | HTTP dataset downloads |
| tqdm | Download and processing progress |
| Kaggle API | Optional Leap dataset download |

---

## 🧠 Machine Learning Architecture

### 1. Hand Landmark Extraction

MediaPipe detects 21 landmarks for each hand.

Each landmark contains:

- X coordinate
- Y coordinate
- Z coordinate

These landmarks are used to build a structured numerical representation of the hand.

### 2. Feature Engineering

The system generates 104 landmark-based features, including:

- Wrist-centred coordinates.
- Hand-size-normalized landmarks.
- 20 landmark distances.
- 21 hand angles.

The same feature extraction implementation is used during both training and prediction to maintain consistency.

### 3. Model Architecture

| Model | Input | Description |
|---|---|---|
| Random Forest | 104 features | Native probability predictions |
| KNN | 104 features | Distance-based classification |
| MLP | 104 features | Neural-network-based classification |
| SVM (RBF) | 104 features | Sigmoid-calibrated probabilities |
| Decision Tree | 104 features | Tree-based classification |
| CNN | 128 × 128 hand crop | Image-based deep learning |
| MobileNetV2 | 128 × 128 hand crop | ImageNet weights, head training and fine-tuning |
| LSTM | 30-step landmark sequence | Temporal gesture recognition |
| 1D-CNN | 30-step landmark sequence | Temporal feature learning |


## 🖥️ Running the Application

After successfully training the required models, launch the application:

```bash
python main.py
```

### Application Modules

| Module | Function |
|---|---|
| Dashboard | Main application overview |
| Image Recognition | Recognize gestures from uploaded images |
| Video Recognition | Analyze uploaded videos |
| Gesture Detection | Work with dynamic gesture clips |
| Model Training | Train and manage models |
| Model Evaluation | Compare trained models |
| Prediction History | Search and manage prediction records |
| Analytics | Visualize gesture statistics |
| Reports | Generate CSV and PDF reports |
| Settings | Configure application preferences |
| About | Application information |

### Prediction Workflow

1. Open Image Recognition or Video Recognition.
2. Upload an image or video.
3. Select a trained model or choose **Best model (auto)**.
4. Start recognition.
5. Review detected gestures and confidence scores.
6. Export or save results when needed.

**Minimum confidence:** The default threshold is `0.5`. Predictions below the configured threshold in Settings are displayed as **Unknown**.

---

## 📁 Project Structure

```text
Hand-Gesture-Recognition-System/
│
├── main.py
├── training_model.py
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── raw/
│   ├── extracted/
│   ├── processed/
│   ├── landmarks/
│   └── sequences/
│
├── models/
│   ├── *.pkl
│   ├── *.keras
│   └── model_metadata.json
│
├── reports/
│   └── training/
│
├── logs/
│
├── assets/
│   └── images/
│
├── src/
│   ├── dataset_downloader/
│   ├── dataset_manager/
│   ├── preprocessing/
│   ├── hand_detection/
│   ├── landmark_extraction/
│   ├── feature_engineering/
│   ├── model_training/
│   ├── model_evaluation/
│   ├── gesture_prediction/
│   ├── video_processing/
│   ├── movement_analysis/
│   ├── analytics/
│   └── report_generator/
│
├── gui/
│   ├── components/
│   ├── dashboard/
│   ├── image_recognition/
│   ├── video_recognition/
│   ├── gesture_detection/
│   ├── training_page/
│   ├── evaluation_page/
│   ├── history_page/
│   ├── analytics_page/
│   ├── reports_page/
│   ├── settings_page/
│   └── about_page/
│
├── database/
│   └── database.py
│
└── utils/
    ├── config.py
    └── helpers.py
```

*This structure represents the main project modules. Generated datasets, trained models, logs, and reports are created as the application runs.*

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| Missing packages or pip conflicts | Create a fresh virtual environment, install `requirements.txt`, and install TensorFlow separately if necessary. |
| No trained models | Run `python training_model.py` before using prediction pages. |
| Re-run training message | Saved models may not match the current code version. Run training again. |
| Dataset download problems | Check the error message and use the official HaGRID repository. Try `--hagrid-source hagrid_512` as an alternative source. |
| Left and right hand labels appear swapped | Enable the **selfie-mirrored** option in Settings when appropriate. |
| Worker process crashes during extraction | Try `--workers 1` to run extraction in one process and expose the underlying error. |
| Exported video does not open | Install a compatible codec pack or try VLC. Videos are written as MP4 using `mp4v`. |
| Dynamic models refuse to train | Check that each gesture has enough labelled clips in `dataset/sequences/`. |

---

## ⚠️ Limitations

- Recognition accuracy depends on MediaPipe successfully detecting the hand.
- Small or distant hands, gloves, heavy motion blur, and extreme camera angles can reduce recognition performance.
- Models trained on HaGRID, which contains mostly indoor images and adult subjects, may generalize less effectively to very different environments.
- Dynamic gesture accuracy depends on the quantity, quality, and diversity of user-provided video clips.
- Webcam input is not included.
- TensorFlow is optional and is required only for the supported deep learning models.
- Native Windows TensorFlow does not provide GPU support; use WSL2 for GPU-based TensorFlow workflows.
- Some components, including the GUI, TensorFlow models, and live HaGRID downloads, may require additional runtime verification in environments where those dependencies or resources are unavailable.

---

## 🔒 Dataset & Model Integrity

The project includes several measures to support reliable training and evaluation:

- CRC verification for downloaded dataset images.
- Official person-level HaGRID data splits.
- Subject-disjoint train, validation, and test separation.
- Clip-level separation for dynamic gesture datasets.
- Validation-based model selection.
- No test-set use during model selection.
- Consistent feature extraction during training and prediction.
- Atomic model saving and verification before replacement.
- Cached landmark extraction to reduce repeated processing.

---

## 🚀 Future Improvements

Potential enhancements for future versions:

- [ ] Real-time webcam gesture recognition.
- [ ] Support for additional static gestures.
- [ ] More dynamic gesture categories.
- [ ] Improved multi-hand gesture analysis.
- [ ] Gesture-based desktop shortcuts.
- [ ] Real-time gesture visualization.
- [ ] More training datasets.
- [ ] Advanced model optimization.
- [ ] Improved prediction analytics.
- [ ] Model export and import management.

---

## 👨‍💻 Developer

**ZaBir Hasan**

Python Developer | Machine Learning Enthusiast | Desktop Application Developer

---

<p align="center">
  <strong>Hand Gesture Recognition and Classification System</strong>
</p>
