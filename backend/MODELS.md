# Model Setup Guide

This guide explains how to set up the required models for the biometric identity system.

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

### Download Model

ECAPA-TDNN ONNX models need to be downloaded manually. Here are options:

1. **Pre-trained ECAPA-TDNN ONNX Model**:
   - Download from: https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb
   - Convert to ONNX format if needed
   - Place in `backend/models/ecapa_tdnn.onnx`

2. **Alternative Sources**:
   - SpeechBrain models: https://huggingface.co/speechbrain
   - ONNX Model Zoo: https://github.com/onnx/models

### Model Requirements

- Input: Audio waveform, sample rate 16000 Hz, mono
- Input shape: (batch_size, sequence_length)
- Output: Speaker embedding (typically 192-dim)
- Format: ONNX 1.x compatible

### Setup Steps

1. Create models directory:
```bash
mkdir -p backend/models
```

2. Download ECAPA-TDNN ONNX model and place it as:
```
backend/models/ecapa_tdnn.onnx
```

3. The system will automatically detect and use the model.

### Required Model

**The ECAPA-TDNN model is required** - the system will fail to start if the model is not found. There is no fallback mechanism. Ensure the model is properly downloaded and placed in the correct location before running the system.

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
- **ECAPA-TDNN**: ONNX Runtime with CPU provider is optimized for CPU inference
- **MediaPipe**: Face mesh model is lightweight and fast
- **librosa**: CPU-efficient feature extraction

## Troubleshooting

### InsightFace Issues

- **Model download fails**: Check internet connection, models download on first use
- **Import error**: Ensure `insightface` is installed: `pip install insightface`

### ECAPA-TDNN Issues

- **Model not found**: Place model in `backend/models/ecapa_tdnn.onnx`
- **ONNX Runtime error**: Ensure `onnxruntime` is installed: `pip install onnxruntime`
- **Shape mismatch**: Ensure audio is 16000 Hz sample rate, mono channel

### MediaPipe Issues

- **No landmarks detected**: Ensure face is clearly visible, good lighting
- **Performance issues**: Reduce video resolution or frame rate
