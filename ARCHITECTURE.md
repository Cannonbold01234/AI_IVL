# System Architecture

## Overview

This is a production-grade biometric identity system for laptop-based payments with strict separation between enrollment and verification engines.

## Core Principles

1. **Laptop-first**: Desktop browser only, optimized for laptop webcam/mic
2. **Short-term identity**: ≤30 days expiry, no long-term storage
3. **Mandatory spoken confirmation**: Every payment requires voice confirmation
4. **No raw media storage**: Only embeddings and metadata stored
5. **Deterministic logic preferred**: Rule-based cross-modal checks
6. **External anti-spoof/deepfake**: Interfaces provided, implementation required

## System Components

### Backend (Python + FastAPI)

#### 1. Enrollment Engine (`app/engines/enrollment_engine.py`)
- **Purpose**: Creates trusted IdentityState
- **Input**: Video + audio from 2-3 spoken phrases
- **Process**:
  1. Decode video/audio
  2. Run anti-spoof + deepfake checks (external APIs)
  3. Extract face embeddings (2-3 frames)
  4. Extract voice embeddings (per phrase)
  5. Extract cross-modal features (lip-audio, jaw-audio)
  6. Compute centroids and variances
  7. Store IdentityState (no raw media)
- **Output**: IdentityState with embeddings, centroids, ranges

#### 2. Verification Engine (`app/engines/verification_engine.py`)
- **Purpose**: Verifies identity against stored IdentityState
- **Input**: Video + audio from single spoken phrase
- **Process**:
  1. Decode video/audio
  2. Extract face embedding (single best frame)
  3. Extract voice embedding
  4. Extract cross-modal features
  5. Compute similarity scores:
     - Face similarity (40% weight)
     - Voice similarity (35% weight)
     - Cross-modal consistency (15% weight)
     - Temporal sanity (10% weight)
  6. Calculate IdentityScore
- **Output**: IdentityScore with decision (approve/retry/reject)

#### 3. Signal Extractors (`app/extractors/`)

**FaceExtractor**:
- Uses `face_recognition` library
- Extracts 128-dimensional face embeddings
- Computes cosine similarity to centroid

**VoiceExtractor**:
- Uses `librosa` for MFCC features
- Extracts spectral features (centroid, rolloff, zero-crossing)
- Creates compact speaker embedding
- Computes cosine similarity to centroid

**CrossModalExtractor**:
- Uses MediaPipe for facial landmarks
- Rule-based (deterministic) checks:
  - Lip-audio delay (synchrony)
  - Jaw motion ↔ audio energy correlation
- No deep learning, fixed thresholds

#### 4. Storage (`app/storage/identity_storage.py`)
- File-based JSON storage
- One file per user (`{user_id}.json`)
- Automatic expiry checking
- No raw media stored

#### 5. API Routes (`app/api/routes.py`)
- `POST /api/enroll`: Enrollment endpoint
- `POST /api/verify`: Payment verification endpoint

### Frontend (Next.js + React)

#### 1. Enrollment Flow (`components/EnrollmentFlow.tsx`)
- Captures 3 phrases sequentially
- Shows live video preview
- Audio waveform visualization
- Sends data to backend for enrollment

#### 2. Payment Flow (`components/PaymentFlow.tsx`)
- AI speaks confirmation phrase first
- User repeats phrase
- Captures video + audio simultaneously
- Sends to backend for verification
- Shows payment result

#### 3. Media Capture (`lib/mediaCapture.ts`)
- Reuses MediaStreams per session
- WebRTC-based capture
- Converts to base64 for API
- Audio waveform visualization

## Data Flow

### Enrollment Flow

```
User → Frontend (capture 3 phrases)
  → Encode video/audio to base64
  → POST /api/enroll
  → EnrollmentEngine
    → Anti-spoof check (external API)
    → Deepfake check (external API)
    → Extract signals
    → Create IdentityState
  → Storage (save IdentityState)
  → Response (success/error)
```

### Payment Flow

```
User → Frontend (enter payment details)
  → AI speaks confirmation phrase
  → User repeats phrase
  → Frontend captures video/audio
  → Encode to base64
  → POST /api/verify
  → Load IdentityState from storage
  → VerificationEngine
    → Extract signals
    → Compute IdentityScore
    → Decision (approve/retry/reject)
  → Response (payment result)
```

## Identity Score Calculation

```
IdentityScore = 
  0.40 × Face Similarity
+ 0.35 × Voice Similarity
+ 0.15 × Cross-Modal Consistency
+ 0.10 × Temporal Sanity
```

**Face Similarity**: Cosine similarity to centroid, adjusted for variance
**Voice Similarity**: Cosine similarity to centroid, adjusted for variance
**Cross-Modal Consistency**: 
  - Lip-audio delay within expected range
  - Jaw-audio correlation within expected range
**Temporal Sanity**:
  - Response latency within expected range
  - Phrase duration realistic (1-5 seconds)

## Decision Logic

- **Score ≥ 0.95**: Approve payment
- **Score 0.90-0.95**: Retry once
- **Score < 0.90**: Reject / fallback

## Security Features

1. **No raw media storage**: Only embeddings stored
2. **Short-term identity**: Expires after 30 days
3. **Cross-modal verification**: Prevents simple replay attacks
4. **Temporal checks**: Validates response timing
5. **External anti-spoof/deepfake**: Can integrate specialized services
6. **Early-exit on failures**: Immediate rejection on low scores

## Performance Optimizations

1. **Reuse MediaStreams**: Frontend reuses streams per session
2. **Early-exit**: Stop processing on low scores
3. **Incremental processing**: Process frames as they arrive
4. **CPU-only**: No GPU assumptions, works on any laptop
5. **Memory-efficient**: <100MB per session target
6. **Low-latency**: <300ms verification target

## External API Integration Points

### Anti-Spoof Checker
```python
class AntiSpoofChecker:
    async def check(self, video_frames: List[np.ndarray]) -> Tuple[bool, Optional[str]]:
        # Implement external API call
        # Return (is_valid, error_message)
```

### Deepfake Checker
```python
class DeepfakeChecker:
    async def check(self, video_frames: List[np.ndarray]) -> Tuple[bool, Optional[str]]:
        # Implement external API call
        # Return (is_valid, error_message)
```

## Storage Format

IdentityState JSON structure:
```json
{
  "face_embeddings": [[...], [...], ...],
  "voice_embeddings": [[...], [...], ...],
  "face_centroid": [...],
  "voice_centroid": [...],
  "face_variance": 0.123,
  "voice_variance": 0.456,
  "lip_audio_delay_range": [-0.1, 0.2],
  "jaw_audio_correlation_range": [0.3, 0.9],
  "response_latency_range": [0.5, 2.0],
  "created_at": "2024-01-01T12:00:00",
  "expires_at": "2024-01-31T12:00:00"
}
```

## Future Enhancements

1. **Identity update**: Incremental updates after successful verifications
2. **Multi-factor**: Additional signals if needed
3. **Adaptive thresholds**: Adjust based on user history
4. **Better video concatenation**: Properly combine multiple phrases
5. **Streaming processing**: Real-time frame processing
6. **Metrics dashboard**: Monitor system performance
