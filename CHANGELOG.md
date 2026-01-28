# Changelog

## Latest Updates

### Model Upgrades

#### Face Embedding: InsightFace (ArcFace)
- **Replaced**: `face_recognition` library
- **New**: InsightFace with ArcFace models
- **Benefits**: 
  - Higher accuracy (512-dim embeddings vs 128-dim)
  - Better CPU optimization
  - Automatic model download
  - Support for multiple model sizes (buffalo_l, buffalo_s, buffalo_m)

#### Voice Embedding: ECAPA-TDNN (ONNX Runtime)
- **Replaced**: librosa MFCC features (fallback still available)
- **New**: ECAPA-TDNN speaker embedding model via ONNX Runtime
- **Benefits**:
  - State-of-the-art speaker recognition accuracy
  - CPU-optimized inference via ONNX Runtime
  - 192-dim speaker embeddings
  - Automatic fallback to librosa if model not found

#### Cross-Modal Features: MediaPipe (Unchanged)
- **Lip landmarks**: MediaPipe Face Mesh for lip opening distance
- **Jaw landmarks**: MediaPipe Face Mesh for jaw motion tracking
- **Status**: Already using MediaPipe, no changes needed

#### Audio Energy: librosa (Unchanged)
- **Status**: Still using librosa for audio energy extraction
- **Usage**: RMS energy envelope for cross-modal correlation

#### Speech Timing: Web Audio API
- **Added**: Web Audio timestamps for precise speech timing
- **Features**:
  - `AudioContext.currentTime` for audio-accurate timing
  - `performance.now()` for high-resolution timestamps
  - Synchronized video/audio capture timing

### Technical Changes

#### Backend
- Updated `FaceExtractor` to use InsightFace
- Updated `VoiceExtractor` to use ECAPA-TDNN with ONNX Runtime
- Added automatic model detection and fallback mechanisms
- Improved error handling for missing models

#### Frontend
- Added `captureAudioWithTimestamps()` function
- Updated `PaymentFlow` to use Web Audio timestamps
- Updated `EnrollmentFlow` to use Web Audio timestamps
- Improved timing accuracy for speech synchronization

#### Dependencies
- Added: `insightface==0.7.3`
- Added: `onnxruntime==1.16.3`
- Added: `onnx==1.15.0`
- Removed: `face-recognition==1.3.0` (replaced by InsightFace)
- Kept: `librosa==0.10.1` (for fallback and audio energy)

### Migration Notes

1. **Face Recognition**: No code changes needed - InsightFace is a drop-in replacement
2. **Voice Recognition**: ECAPA-TDNN model is optional - system works without it (uses librosa fallback)
3. **Timing**: Web Audio timestamps provide more accurate timing but are backward compatible

### Performance Impact

- **Face Extraction**: Slightly slower first run (model download), then comparable or faster
- **Voice Extraction**: Faster with ECAPA-TDNN ONNX model, librosa fallback is similar to before
- **Overall**: Improved accuracy with minimal performance impact

### Next Steps

1. Download ECAPA-TDNN ONNX model (see `backend/MODELS.md`)
2. Test with new models
3. Adjust thresholds if needed (new embeddings may have different similarity ranges)
