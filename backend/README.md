# Backend - Biometric Identity System

FastAPI backend for biometric identity enrollment and verification.

## Installation

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the backend directory and configure:

```env
HOST=0.0.0.0
PORT=8000
IDENTITY_EXPIRY_DAYS=30
MAX_PAYMENT_AMOUNT=100000
IDENTITY_SCORE_APPROVE=0.95
IDENTITY_SCORE_RETRY_MIN=0.90
IDENTITY_SCORE_RETRY_MAX=0.95
```

## Model Setup

**Important**: Model files are excluded from git. You must download them separately:

1. **ECAPA-TDNN model** (required): Download and place at `backend/models/ecapa_tdnn.onnx`
   - See `MODELS.md` for download instructions
   
2. **MediaPipe Face Landmarker** (auto-downloads): Will download automatically on first use to `backend/models/face_landmarker.task`

3. **InsightFace models** (auto-downloads): Will download automatically on first use to `~/.insightface/models/`

See `MODELS.md` for detailed model setup instructions.

## Running

```bash
python -m app.main
```

Or with uvicorn directly:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## API Endpoints

### POST `/api/enroll`

Enroll a new identity.

**Request:**
```json
{
  "video_data": "base64_encoded_video",
  "audio_data": "base64_encoded_audio",
  "phrase_texts": ["phrase1", "phrase2", "phrase3"],
  "prompt_end_time": 1234567890.0,
  "capture_start_time": 1234567891.0,
  "capture_end_time": 1234567895.0,
  "user_id": "user123"
}
```

**Response:**
```json
{
  "success": true,
  "message": "Enrollment successful",
  "expires_at": "2024-01-31T12:00:00"
}
```

### POST `/api/verify`

Verify identity and process payment.

**Request:**
```json
{
  "amount": 3000,
  "merchant_id": "MERCHANT_001",
  "item_description": "jacket",
  "user_id": "user123",
  "video_data": "base64_encoded_video",
  "audio_data": "base64_encoded_audio",
  "phrase_text": "Buy this three thousand rupees jacket",
  "prompt_end_time": 1234567890.0,
  "capture_start_time": 1234567891.0,
  "capture_end_time": 1234567895.0
}
```

**Response:**
```json
{
  "success": true,
  "payment_id": "PAY_user123_1234567895",
  "message": "Payment successful",
  "identity_score": 0.96,
  "requires_retry": false
}
```

## Architecture

### Engines

- **EnrollmentEngine**: Creates IdentityState from enrollment data
- **VerificationEngine**: Verifies identity against stored IdentityState

### Extractors

- **FaceExtractor**: Extracts face embeddings using InsightFace (ArcFace)
- **VoiceExtractor**: Extracts speaker embeddings using ECAPA-TDNN (ONNX Runtime)
- **CrossModalExtractor**: Extracts lip-audio and jaw-audio consistency using MediaPipe Face Mesh

### Storage

Identity states are stored as JSON files in `./storage/identities/`. This directory is excluded from git via `.gitignore`.

## External API Integration

Implement the following interfaces:

- `AntiSpoofChecker.check()` - Check for spoofing attacks
- `DeepfakeChecker.check()` - Check for deepfake attacks

These are currently stubbed and return `True` by default.
