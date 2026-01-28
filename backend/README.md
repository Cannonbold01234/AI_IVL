# Backend - Biometric Identity System

FastAPI backend for biometric identity enrollment and verification.

## Installation

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and configure:

```env
HOST=0.0.0.0
PORT=8000
IDENTITY_EXPIRY_DAYS=30
MAX_PAYMENT_AMOUNT=100000
```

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

- **FaceExtractor**: Extracts face embeddings using face_recognition
- **VoiceExtractor**: Extracts speaker embeddings using librosa MFCC
- **CrossModalExtractor**: Extracts lip-audio and jaw-audio consistency

### Storage

Identity states are stored as JSON files in `./storage/identities/`.

## External API Integration

Implement the following interfaces:

- `AntiSpoofChecker.check()` - Check for spoofing attacks
- `DeepfakeChecker.check()` - Check for deepfake attacks

These are currently stubbed and return `True` by default.
