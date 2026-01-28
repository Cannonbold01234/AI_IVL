# Model Setup Guide

This guide explains how to set up the required models for the biometric identity system.

**Note**: Model files (`.onnx`, `.task`) are excluded from git via `.gitignore` due to their size. You must download them separately as described below.

## Face Embedding: InsightFace (ArcFace)

### Installation

InsightFace will automatically download models on first use. The default model is `buffalo_l` (large, best accuracy).

```bash
pip install insightface
```

### Model Options

- `buffalo_l`: Large model (best accuracy, slower)
- `buffalo_s`: Small model (faster, slightly lower accuracy)
- `buffalo_m`: Medium model (balanced)

Models are automatically downloaded to `~/.insightface/models/` on first use.

### Usage

The `FaceExtractor` class automatically initializes InsightFace:

```python
from app.extractors import FaceExtractor

extractor = FaceExtractor(model_name='buffalo_l')  # or 'buffalo_s' for speed
```

## Voice Embedding: ECAPA-TDNN (ONNX Runtime)

### Installation

ECAPA-TDNN is a state-of-the-art speaker recognition model. The ONNX model must be downloaded manually.

```bash
pip install onnxruntime librosa
```

### Model Download

The ECAPA-TDNN ONNX model must be downloaded and placed in `backend/models/ecapa_tdnn.onnx`:

```bash
cd backend
python download_ecapa_model.py
```

This will download the pre-trained ECAPA-TDNN512 model from Wespeaker (HuggingFace) and save it as `backend/models/ecapa_tdnn.onnx`.

### Model Requirements

- Input: Audio waveform, sample rate 16000 Hz, mono
- Output: Speaker embedding (192-dim for ECAPA-TDNN512)
- Format: ONNX model (~25MB)
- Framework: ONNX Runtime (CPU-optimized)

### Setup Steps

1. Install dependencies:
```bash
pip install onnxruntime librosa
```

2. Download the ECAPA-TDNN model:
```bash
cd backend
python download_ecapa_model.py
```

3. Verify the model is in place:
```bash
ls backend/models/ecapa_tdnn.onnx
```

### How It Works

The system uses ECAPA-TDNN for speaker embedding extraction:
- Audio is preprocessed (normalized, resampled to 16kHz, mono)
- The ONNX model processes the audio waveform
- The model outputs a speaker embedding vector (192-dim)
- Embeddings are L2-normalized for cosine similarity computation

### Performance Notes

- **Model size**: ~25MB ONNX model
- **Inference**: CPU-optimized via ONNX Runtime, very fast
- **Accuracy**: State-of-the-art speaker recognition performance (trained on VoxCeleb2)
- **Embedding dimension**: 192-dim (compact and efficient)

## Lip and Jaw Landmarks: MediaPipe

MediaPipe is automatically installed and requires no additional setup. The face mesh model is downloaded automatically on first use.

### Features Used

- **Lip landmarks**: Upper and lower lip points for lip opening distance
- **Jaw landmarks**: Jaw points for jaw motion tracking

## Audio Energy: librosa

librosa is used for audio energy extraction (RMS energy envelope). No additional setup required.

## Web Audio Timestamps (Frontend)

The frontend uses Web Audio API for precise speech timing. No additional setup required - it's built into modern browsers.

### Features

- `AudioContext.currentTime`: Precise audio timing
- `performance.now()`: High-resolution timestamps
- Synchronized video/audio capture timing

## Verification

To verify models are working:

```python
# Test face extractor
from app.extractors import FaceExtractor
import cv2
import numpy as np

extractor = FaceExtractor()
# Load a test image
img = cv2.imread('test_face.jpg')
embedding = extractor.extract_embedding(img)
print(f"Face embedding shape: {embedding.shape}")

# Test voice extractor
from app.extractors import VoiceExtractor
import librosa

extractor = VoiceExtractor()
audio, sr = librosa.load('test_audio.wav', sr=16000)
embedding = extractor.extract_embedding(audio)
print(f"Voice embedding shape: {embedding.shape}")
```

## Performance Notes

- **InsightFace**: First run downloads model (~100MB), subsequent runs are fast
- **ECAPA-TDNN**: ONNX model (~25MB), CPU-optimized inference via ONNX Runtime
- **MediaPipe**: Face mesh model is lightweight and fast
- **librosa**: CPU-efficient feature extraction

## Troubleshooting

### InsightFace Issues

- **Model download fails**: Check internet connection, models download on first use
- **Import error**: Ensure `insightface` is installed: `pip install insightface`

### ECAPA-TDNN Issues

- **Model not found**: Run `python backend/download_ecapa_model.py` to download the model
- **Import error**: Ensure `onnxruntime` and `librosa` are installed: `pip install onnxruntime librosa`
- **ONNX Runtime errors**: Ensure `onnxruntime>=1.20.0` is installed
- **Model loading fails**: Verify the model file exists at `backend/models/ecapa_tdnn.onnx` and is valid
- **Audio format**: Ensure audio is 16000 Hz sample rate, mono channel

### MediaPipe Issues

- **No landmarks detected**: Ensure face is clearly visible, good lighting
- **Performance issues**: Reduce video resolution or frame rate
