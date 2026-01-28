# Enrollment Process Documentation

This document provides a detailed, step-by-step explanation of how the enrollment process works in the backend.

## Overview

The enrollment process creates a trusted short-term `IdentityState` that captures biometric and behavioral features of a user. This identity is used for subsequent verification during payment transactions. The enrollment process involves multiple stages: media decoding, security checks, feature extraction, and identity creation.

## API Endpoint

**POST** `/enroll`

**Request Body:**
```json
{
  "user_id": "string",
  "video_data": "base64_encoded_video",
  "audio_data": "base64_encoded_audio",
  "phrase_texts": ["phrase1", "phrase2", "phrase3"],
  "prompt_end_time": 0.0,
  "capture_start_time": 0.0,
  "capture_end_time": 0.0
}
```

---

## Step-by-Step Process

### API Route Level (`/app/api/routes.py`)

#### Step 0: Request Validation

**Location:** `routes.py` - `enroll()` function

**What happens:**
1. Validates that `video_data` is not empty
2. Validates that `audio_data` is not empty
3. Validates that `phrase_texts` contains at least one phrase
4. Validates that `user_id` is not empty
5. Validates that `capture_end_time > capture_start_time`

**If validation fails:** Returns HTTP 400 with error details

**If validation passes:** Proceeds to Step 1

---

#### Step 1: Check Existing Identity

**Location:** `routes.py` - `enroll()` function

**What happens:**
1. Checks if an identity already exists for the given `user_id` using `identity_storage.exists(user_id)`
2. If identity exists and is not expired:
   - Returns `{"success": False, "message": "Identity already exists and is not expired"}`
   - Enrollment is rejected
3. If no identity exists or it's expired:
   - Proceeds to Step 2

---

#### Step 2: Call Enrollment Engine

**Location:** `routes.py` - `enroll()` function

**What happens:**
1. Calls `enrollment_engine.enroll()` with:
   - `video_data`: Base64 encoded video string
   - `audio_data`: Base64 encoded audio string
   - `phrase_texts`: List of phrases spoken
   - `prompt_end_time`: Timestamp when prompt ended
   - `capture_start_time`: Timestamp when capture started
   - `capture_end_time`: Timestamp when capture ended

2. If enrollment engine returns `None`:
   - Returns HTTP 400 with error message
   - Enrollment fails

3. If enrollment engine returns `IdentityState`:
   - Proceeds to Step 3

---

#### Step 3: Save Identity to Storage

**Location:** `routes.py` - `enroll()` function

**What happens:**
1. Saves the `IdentityState` object to storage using `identity_storage.save(user_id, identity)`
2. The identity is persisted for future verification

**Success Response:**
```json
{
  "success": true,
  "message": "Enrollment successful",
  "expires_at": "2026-02-27T12:00:00"
}
```

---

### Enrollment Engine Level (`/app/engines/enrollment_engine.py`)

The enrollment engine performs the core biometric processing. It consists of 7 main steps:

---

#### Enrollment Engine - Step 1: Decoding Media Files

**Location:** `enrollment_engine.py` - `enroll()` method

**What happens:**

1. **Video Decoding:**
   - Calls `media_decoder.decode_video(video_data)`
   - Decodes base64 string to bytes
   - Writes bytes to temporary `.webm` file
   - Uses OpenCV (`cv2.VideoCapture`) to read video frames
   - Extracts all frames as BGR numpy arrays
   - Cleans up temporary file
   - Returns list of frames: `List[np.ndarray]`

2. **Audio Decoding:**
   - Calls `media_decoder.decode_audio(audio_data)`
   - Decodes base64 string to bytes
   - Writes bytes to temporary `.wav` file
   - Uses `librosa.load()` to load audio at 16kHz sample rate
   - Converts to mono waveform
   - Cleans up temporary file
   - Returns audio waveform: `np.ndarray` (16kHz, mono)

**Validation:**
- If no frames extracted: Returns `(None, "Failed to decode video")`
- If audio is None: Returns `(None, "Failed to decode audio")`

**Output:**
- `frames`: List of video frames (BGR format)
- `audio_waveform`: Audio waveform array (16kHz, mono)

---

#### Enrollment Engine - Step 2: Running Security Checks

**Location:** `enrollment_engine.py` - `enroll()` method

**What happens:**

1. **Anti-Spoof Check:**
   - Calls `anti_spoof_checker.check(frames)`
   - Currently a placeholder that returns `(True, None)`
   - **TODO:** Implement external API call for anti-spoofing detection
   - Checks for presentation attacks (photos, videos, masks)

2. **Deepfake Check:**
   - Calls `deepfake_checker.check(frames)`
   - Currently a placeholder that returns `(True, None)`
   - **TODO:** Implement external API call for deepfake detection
   - Checks for AI-generated or manipulated video content

**Validation:**
- If anti-spoof check fails: Returns `(None, "Anti-spoof check failed: {error}")`
- If deepfake check fails: Returns `(None, "Deepfake check failed: {error}")`

**If both checks pass:** Proceeds to Step 3

---

#### Enrollment Engine - Step 3: Extracting Face Embeddings

**Location:** `enrollment_engine.py` - `enroll()` method

**What happens:**

1. **Face Extraction:**
   - Calls `face_extractor.extract_from_frames(frames, max_count=3)`
   - Processes up to 3 frames from the video

2. **For each frame:**
   - Converts BGR frame to RGB (InsightFace expects RGB)
   - Uses InsightFace `FaceAnalysis` app with `buffalo_s` model
   - Detects faces in the frame using ArcFace model
   - Extracts face embedding (512-dimensional vector)
   - Uses the first detected face if multiple faces found
   - Returns normalized embedding vector

3. **Result:**
   - Collects up to 3 face embeddings (one per frame)
   - Each embedding is a 512-dimensional normalized vector

**Technical Details:**
- **Model:** InsightFace ArcFace (`buffalo_s` for speed, `buffalo_l` for accuracy)
- **Embedding Dimension:** 512
- **Normalization:** Embeddings are already normalized (L2 norm = 1)
- **Face Detection:** Uses CPU-only execution provider

**Validation:**
- If no face embeddings extracted: Returns `(None, "Failed to extract face embeddings")`
- Possible reasons: no face detected, face too small, detection failed

**If embeddings extracted:** Proceeds to Step 4

---

#### Enrollment Engine - Step 4: Extracting Voice Embeddings

**Location:** `enrollment_engine.py` - `enroll()` method

**What happens:**

1. **Audio Segmentation:**
   - Calls `split_audio_phrases(audio_waveform, num_phrases=len(phrase_texts))`
   - Uses energy-based segmentation:
     - Computes RMS energy in 25ms frames with 10ms hop
     - Sets threshold at 30% of mean energy
     - Finds continuous speech segments
     - Extracts segments corresponding to phrases

2. **Fallback Segmentation:**
   - If segmentation finds fewer phrases than expected:
     - Splits audio into equal segments (one per phrase)
     - Each segment gets `len(audio_waveform) // len(phrase_texts)` samples

3. **Voice Embedding Extraction:**
   - Calls `voice_extractor.extract_from_phrases(audio_phrases, max_count=len(phrase_texts))`
   - For each audio phrase:
     - Preprocesses audio:
       - Ensures mono channel
       - Normalizes to [-1, 1] range
       - Resamples to 16kHz if needed
     - Computes mel-spectrogram:
       - FFT window: 512 samples (32ms at 16kHz)
       - Hop length: 160 samples (10ms)
       - Mel bins: 80
       - Frequency range: 0-8000 Hz (Nyquist for 16kHz)
     - Converts to log scale (dB)
     - Normalizes to [-1, 1] range
     - Transposes to (time_frames, 80) shape
     - Runs ECAPA-TDNN ONNX model inference
     - Extracts speaker embedding (typically 192-dimensional)
     - Normalizes embedding (L2 normalization)

4. **Result:**
   - Collects voice embeddings (one per phrase)
   - Each embedding is a normalized vector (typically 192-dim)

**Technical Details:**
- **Model:** ECAPA-TDNN (via ONNX Runtime)
- **Model Path:** `backend/models/ecapa_tdnn.onnx`
- **Sample Rate:** 16kHz (required)
- **Minimum Length:** 0.5 seconds (8000 samples)
- **Maximum Length:** 10 seconds (160000 samples)
- **Preprocessing:** Mel-spectrogram with 80 mel bins

**Validation:**
- If no audio phrases after segmentation: Returns `(None, "Failed to segment audio into phrases...")`
- If no voice embeddings extracted: Returns `(None, "Failed to extract voice embeddings...")`

**If embeddings extracted:** Proceeds to Step 5

---

#### Enrollment Engine - Step 5: Extracting Cross-Modal Features

**Location:** `enrollment_engine.py` - `enroll()` method

**What happens:**

1. **Frame-Audio Alignment:**
   - Divides video frames into chunks corresponding to phrases
   - `frames_per_phrase = len(frames) // len(phrase_texts)`
   - Each phrase gets approximately equal number of frames

2. **For each phrase:**
   - Extracts corresponding video frames
   - Extracts corresponding audio segment
   - Calls `cross_modal_extractor.process_frames(phrase_frames, phrase_audio)`

3. **Cross-Modal Processing (per phrase):**
   - **Face Landmark Detection:**
     - Uses MediaPipe FaceLandmarker model
     - Detects 468 face landmarks per frame
     - Converts frames from BGR to RGB
   
   - **Lip Distance Extraction:**
     - Extracts upper lip landmarks (indices: 61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318)
     - Extracts lower lip landmarks (indices: 78, 95, 88, 178, 87, 14, 317, 402, 318, 324)
     - Computes vertical distance between upper and lower lip centroids
     - Tracks lip opening distance over frames
   
   - **Jaw Motion Extraction:**
     - Extracts jaw landmarks (indices: 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323)
     - Computes horizontal jaw width (max - min x-coordinates)
     - Tracks jaw opening distance over frames
   
   - **Audio Energy Extraction:**
     - Computes RMS energy in 25ms frames with 10ms hop
     - Creates audio energy envelope over time
   
   - **Lip-Audio Delay Computation:**
     - Resamples lip distances to audio timebase (10ms intervals)
     - Normalizes both signals (zero mean, unit variance)
     - Computes cross-correlation between lip motion and audio energy
     - Finds peak correlation to determine delay
     - Converts delay to seconds
     - Positive delay = audio lags video, negative = audio leads video
   
   - **Jaw-Audio Correlation Computation:**
     - Resamples jaw motions to audio timebase
     - Computes Pearson correlation coefficient between jaw motion and audio energy
     - Returns correlation value between -1 and 1

4. **Result:**
   - Collects lip-audio delays (one per phrase)
   - Collects jaw-audio correlations (one per phrase)

**Technical Details:**
- **MediaPipe Model:** `face_landmarker.task` (downloaded automatically)
- **Landmark Count:** 468 points per face
- **Video FPS:** Assumed 30 FPS
- **Audio Sample Rate:** 16kHz
- **Energy Frame Length:** 25ms
- **Energy Hop Length:** 10ms

**If features extracted:** Proceeds to Step 6

---

#### Enrollment Engine - Step 6: Computing Temporal Features

**Location:** `enrollment_engine.py` - `enroll()` method

**What happens:**

1. **Response Latency:**
   - Computes: `response_latency = capture_start_time - prompt_end_time`
   - Measures time between prompt ending and user starting to speak
   - Used to detect automated/bot responses

2. **Phrase Duration:**
   - Computes: `phrase_duration = capture_end_time - capture_start_time`
   - Measures total time taken to speak all phrases
   - Used to detect unnatural speech patterns

**Output:**
- `response_latency`: Time in seconds
- `phrase_duration`: Time in seconds

**Proceeds to Step 7**

---

#### Enrollment Engine - Step 7: Creating Identity State

**Location:** `enrollment_engine.py` - `enroll()` method

**What happens:**

1. **Create IdentityState Object:**
   - Initializes `IdentityState` with:
     - `face_embeddings`: List of face embeddings (converted to lists)
     - `voice_embeddings`: List of voice embeddings (converted to lists)

2. **Compute Centroids and Variances:**
   - Calls `identity.compute_centroids_and_variance()`
   - **Face Centroid:**
     - Computes mean of all face embeddings: `np.mean(face_embeddings, axis=0)`
     - Creates 512-dimensional centroid vector
   - **Voice Centroid:**
     - Computes mean of all voice embeddings: `np.mean(voice_embeddings, axis=0)`
     - Creates centroid vector (typically 192-dim)
   - **Variances:**
     - Computes variance of face embeddings: `np.var(face_embeddings)`
     - Computes variance of voice embeddings: `np.var(voice_embeddings)`
     - Used to adjust similarity thresholds during verification

3. **Set Cross-Modal Ranges:**
   - **Lip-Audio Delay Range:**
     - If delays extracted: `(min(delays), max(delays))`
     - If no delays: Default `(-0.2, 0.2)` seconds
   - **Jaw-Audio Correlation Range:**
     - If correlations extracted: `(min(correlations), max(correlations))`
     - If no correlations: Default `(0.3, 1.0)`

4. **Set Response Latency Range:**
   - Computes: `(max(0.0, response_latency - 0.5), response_latency + 1.0)`
   - Creates tolerance window around observed latency
   - Used to detect timing anomalies during verification

5. **Set Expiry:**
   - Sets `expires_at = datetime.utcnow() + timedelta(days=settings.identity_expiry_days)`
   - Default expiry: 30 days (configurable via `IDENTITY_EXPIRY_DAYS`)

6. **Set Creation Time:**
   - Sets `created_at = datetime.utcnow()`

**Final IdentityState Structure:**
```python
IdentityState(
    face_embeddings=[...],  # List of 512-dim embeddings (max 3)
    voice_embeddings=[...],  # List of 192-dim embeddings (one per phrase)
    face_centroid=[...],     # 512-dim centroid
    voice_centroid=[...],    # 192-dim centroid
    face_variance=0.0,      # Variance of face embeddings
    voice_variance=0.0,     # Variance of voice embeddings
    lip_audio_delay_range=(min, max),  # Expected delay range
    jaw_audio_correlation_range=(min, max),  # Expected correlation range
    response_latency_range=(min, max),  # Expected latency range
    created_at=datetime,
    expires_at=datetime
)
```

**Returns:** `(identity, None)` on success

---

## Error Handling

### Common Error Scenarios

1. **Video Decoding Failure:**
   - Error: "Failed to decode video"
   - Causes: Invalid base64, corrupted video file, unsupported format

2. **Audio Decoding Failure:**
   - Error: "Failed to decode audio"
   - Causes: Invalid base64, corrupted audio file, librosa not installed

3. **No Face Detected:**
   - Error: "Failed to extract face embeddings"
   - Causes: No face in video, face too small, poor lighting, face detection failure

4. **Audio Segmentation Failure:**
   - Error: "Failed to segment audio into phrases"
   - Causes: Audio too short, audio too quiet, no speech detected

5. **Voice Embedding Failure:**
   - Error: "Failed to extract voice embeddings"
   - Causes: Audio too short (< 0.5s), ECAPA-TDNN model error, audio quality issues

6. **Security Check Failure:**
   - Error: "Anti-spoof check failed" or "Deepfake check failed"
   - Causes: Presentation attack detected, manipulated video detected

---

## Data Flow Diagram

```
API Request (POST /enroll)
    ↓
[Validation]
    ↓
[Check Existing Identity]
    ↓
[Enrollment Engine]
    ↓
    ├─→ [Step 1: Decode Media]
    │       ├─→ Video → Frames (BGR)
    │       └─→ Audio → Waveform (16kHz)
    │
    ├─→ [Step 2: Security Checks]
    │       ├─→ Anti-Spoof Check
    │       └─→ Deepfake Check
    │
    ├─→ [Step 3: Extract Face Embeddings]
    │       └─→ InsightFace ArcFace → 512-dim embeddings (max 3)
    │
    ├─→ [Step 4: Extract Voice Embeddings]
    │       ├─→ Audio Segmentation → Phrases
    │       └─→ ECAPA-TDNN → 192-dim embeddings (one per phrase)
    │
    ├─→ [Step 5: Extract Cross-Modal Features]
    │       ├─→ MediaPipe Face Landmarks
    │       ├─→ Lip-Audio Delay
    │       └─→ Jaw-Audio Correlation
    │
    ├─→ [Step 6: Compute Temporal Features]
    │       ├─→ Response Latency
    │       └─→ Phrase Duration
    │
    └─→ [Step 7: Create IdentityState]
            ├─→ Compute Centroids & Variances
            ├─→ Set Cross-Modal Ranges
            ├─→ Set Temporal Ranges
            └─→ Set Expiry
    ↓
[Save to Storage]
    ↓
[Return Success Response]
```

---

## Key Components

### Extractors

1. **FaceExtractor** (`app/extractors/face_extractor.py`)
   - Uses InsightFace ArcFace model
   - Extracts 512-dimensional face embeddings
   - CPU-optimized

2. **VoiceExtractor** (`app/extractors/voice_extractor.py`)
   - Uses ECAPA-TDNN model (ONNX)
   - Extracts speaker embeddings from audio
   - Requires 16kHz mono audio

3. **CrossModalExtractor** (`app/extractors/cross_modal_extractor.py`)
   - Uses MediaPipe Face Landmarker
   - Extracts lip and jaw motion
   - Computes synchronization with audio

### Utilities

1. **MediaDecoder** (`app/utils/media_decoder.py`)
   - Decodes base64 video/audio
   - Uses OpenCV for video
   - Uses librosa for audio

2. **IdentityState** (`app/models/identity.py`)
   - Stores biometric features
   - Computes centroids and variances
   - Manages expiry

---

## Configuration

Key settings in `app/config.py`:

- `IDENTITY_EXPIRY_DAYS`: Number of days before identity expires (default: 30)
- Model paths and thresholds are configured in respective extractor classes

---

## Dependencies

### Required Python Packages

- `numpy`: Numerical operations
- `opencv-python`: Video processing
- `librosa`: Audio processing
- `insightface`: Face recognition
- `onnxruntime`: ECAPA-TDNN model inference
- `mediapipe`: Face landmark detection
- `scipy`: Signal processing and statistics
- `fastapi`: API framework
- `pydantic`: Data validation

### Required Models

1. **InsightFace Model:** Downloaded automatically on first use (`buffalo_s`)
2. **ECAPA-TDNN Model:** `backend/models/ecapa_tdnn.onnx` (must be downloaded separately)
3. **MediaPipe Model:** `backend/models/face_landmarker.task` (downloaded automatically)

---

## Performance Considerations

1. **Face Extraction:** Processes max 3 frames to balance accuracy and speed
2. **Voice Extraction:** Processes one embedding per phrase
3. **Cross-Modal:** Processes all frames but uses efficient MediaPipe model
4. **CPU-Only:** All models use CPU execution provider for consistency

---

## Future Enhancements

1. **Anti-Spoof Check:** Implement external API integration
2. **Deepfake Check:** Implement external API integration
3. **Model Optimization:** Consider GPU acceleration for production
4. **Caching:** Cache model loading for faster subsequent enrollments
5. **Batch Processing:** Support batch enrollment for multiple users

---

## Testing

To test enrollment:

1. Ensure all models are downloaded
2. Send POST request to `/enroll` with valid base64 video/audio
3. Check logs for detailed step-by-step progress
4. Verify identity is saved to storage
5. Test verification with enrolled identity

---

## Troubleshooting

### Common Issues

1. **"ECAPA-TDNN model not found"**
   - Solution: Run `python backend/download_ecapa_model.py`

2. **"No face detected"**
   - Solution: Ensure good lighting, face clearly visible, sufficient resolution

3. **"Failed to segment audio"**
   - Solution: Ensure clear speech, adequate volume, sufficient duration

4. **"librosa not installed"**
   - Solution: `pip install librosa`

5. **"insightface not installed"**
   - Solution: `pip install insightface`

---

## Logging

The enrollment process logs detailed information at each step:

- `INFO`: Normal progress and success messages
- `DEBUG`: Detailed technical information
- `WARNING`: Non-fatal issues (fallbacks, missing data)
- `ERROR`: Fatal errors that stop enrollment

Check logs for step-by-step progress and debugging information.
