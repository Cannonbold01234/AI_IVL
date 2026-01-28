# Frontend - Biometric Identity System

Next.js frontend for biometric identity enrollment and payment verification.

## Installation

```bash
npm install
```

## Configuration

Create a `.env.local` file in the frontend directory:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

**Note**: `.env.local` files are excluded from git via `.gitignore` for security.

## Running

```bash
npm run dev
```

The app will be available at `http://localhost:3000`

## Features

- **Enrollment Flow**: Capture 3 phrases for identity enrollment
- **Payment Flow**: Verify identity with spoken confirmation phrase
- **Real-time audio waveform**: Visual feedback during capture
- **Webcam preview**: Live video feed during capture
- **Conversational UX**: AI speaks confirmation phrases

## Components

- `EnrollmentFlow`: Handles identity enrollment
- `PaymentFlow`: Handles payment verification
- `mediaCapture`: Utilities for webcam/microphone capture

## Browser Requirements

- Modern browser with WebRTC support
- Chrome, Firefox, or Edge recommended
- HTTPS required for production (or localhost for development)
