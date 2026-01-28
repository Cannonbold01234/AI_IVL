# Biometric Identity System for Laptop-Based Payments

A production-grade biometric identity system for secure laptop-based payments using webcam and microphone.

## Features

- **Short-term identity** (≤30 days expiry)
- **Mandatory spoken confirmation** for every payment
- **CPU-efficient** and **memory-efficient** design
- **Low-latency** verification (<300ms target)
- **Separate enrollment and verification engines**
- **Cross-modal consistency checks** (lip-audio, jaw-audio synchrony)
- **No raw video/audio storage** - only embeddings and metadata
- **InsightFace (ArcFace)** for high-accuracy face embeddings
- **ECAPA-TDNN** (ONNX Runtime) for speaker embeddings
- **MediaPipe** for lip and jaw landmark tracking
- **Web Audio timestamps** for precise speech timing

## Architecture

### Backend (Python + FastAPI)
- **Enrollment Engine**: Creates trusted IdentityState from 2-3 spoken phrases
- **Verification Engine**: Verifies identity against stored IdentityState
- **Signal Extractors**: Face embeddings, voice embeddings, cross-modal physics
- **Storage**: File-based identity storage (JSON)

### Frontend (Next.js + React)
- **Laptop-first** responsive design
- **Webcam + microphone** capture
- **Conversational voice-driven UX**
- **Minimal DOM updates** during capture
- **Audio waveform visualization**

## Quick Start

### Backend Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Create .env file (see backend/README.md for configuration options)
# .env files are excluded from git for security

# Download ECAPA-TDNN model for voice embeddings (REQUIRED)
# See backend/MODELS.md for details
mkdir -p models
# Place ecapa_tdnn.onnx in models/ directory
# Note: Model files are gitignored - download them separately

# Run server
python -m app.main
```

**Note**: InsightFace models download automatically on first use. **ECAPA-TDNN model is required** - the system will fail to start if the model is not found.

The backend will start on `http://localhost:8000`

### Frontend Setup

```bash
cd frontend
npm install

# Create .env.local file (see frontend/README.md for configuration)
# .env.local files are excluded from git for security

# Run development server
npm run dev
```

The frontend will start on `http://localhost:3000`

## Usage

1. **Enrollment** (first time or after 30 days):
   - Enter User ID
   - Click "Enroll Identity"
   - Initialize camera and microphone
   - Speak 3 phrases when prompted
   - Wait for enrollment confirmation

2. **Payment**:
   - Enter User ID
   - Click "Make Payment"
   - Enter amount and item description
   - Initialize camera and microphone
   - AI will speak a confirmation phrase
   - Repeat the phrase when prompted
   - Payment is processed based on identity verification

## System Requirements

- **Backend**: Python 3.8+, CPU-only (no GPU required)
- **Frontend**: Modern browser with WebRTC support (Chrome, Firefox, Edge)
- **Hardware**: Webcam and microphone (laptop built-in is fine)

## Configuration

### Backend Configuration (`.env`)

```env
HOST=0.0.0.0
PORT=8000
IDENTITY_EXPIRY_DAYS=30
MAX_PAYMENT_AMOUNT=100000
IDENTITY_SCORE_APPROVE=0.95
IDENTITY_SCORE_RETRY_MIN=0.90
IDENTITY_SCORE_RETRY_MAX=0.95
```

### Frontend Configuration (`.env.local`)

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

## Identity Score Calculation

```
IdentityScore = 
  0.40 × Face Similarity
+ 0.35 × Voice Similarity
+ 0.15 × Cross-Modal Consistency
+ 0.10 × Temporal Sanity
```

**Decision Thresholds:**
- `≥ 0.95`: Approve payment
- `0.90 - 0.95`: Retry once
- `< 0.90`: Reject / fallback

## Models Used

- **Face Embeddings**: InsightFace (ArcFace) - automatically downloads on first use to `~/.insightface/models/`
- **Voice Embeddings**: ECAPA-TDNN (ONNX Runtime) - **required**, must be downloaded and placed in `backend/models/ecapa_tdnn.onnx`
- **Lip/Jaw Landmarks**: MediaPipe Face Mesh - automatically downloads on first use to `backend/models/face_landmarker.task`
- **Audio Energy**: librosa (always available)

**Note**: Model files (`.onnx`, `.task`) are excluded from git via `.gitignore` due to their size. Download them separately following the instructions in `backend/MODELS.md`.

See `backend/MODELS.md` for detailed model setup instructions.

## External API Integration

The system includes interfaces for:
- **Anti-spoof checking** (`AntiSpoofChecker`)
- **Deepfake detection** (`DeepfakeChecker`)

These are currently stubbed and should be connected to your preferred external APIs.

## Project Structure

```
.
├── backend/
│   ├── app/
│   │   ├── api/          # FastAPI routes
│   │   ├── engines/      # Enrollment & Verification engines
│   │   ├── extractors/   # Signal extractors
│   │   ├── models/       # Data models
│   │   ├── storage/      # Identity storage
│   │   ├── utils/        # Utilities & metrics
│   │   ├── config.py     # Configuration
│   │   └── main.py       # FastAPI app
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── app/              # Next.js app directory
│   ├── components/       # React components
│   ├── lib/              # Utilities & API client
│   └── package.json
└── README.md
```

## Security Considerations

- **No raw media storage**: Only embeddings and metadata are stored
- **Short-term identity**: Expires after 30 days of inactivity
- **Cross-modal verification**: Prevents simple replay attacks
- **Temporal checks**: Validates response latency and phrase duration
- **External anti-spoof/deepfake**: Can be integrated with specialized services

## Performance Targets

- **Backend compute per verification**: < 300ms
- **Per-session memory usage**: < 100 MB
- **Early-exit on failures**: Immediate rejection on low scores
- **Streaming processing**: Incremental frame/audio processing

## License

This is a production-grade system template. Ensure compliance with local biometric data regulations before deployment.
