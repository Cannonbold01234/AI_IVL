# Quick Start Guide

## Prerequisites

- Python 3.8+ installed
- Node.js 18+ and npm installed
- Webcam and microphone (laptop built-in is fine)

## Step 1: Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create .env file (copy from .env.example if it exists, or create manually)
# Add at minimum:
# HOST=0.0.0.0
# PORT=8000

# Start backend server
python -m app.main
```

Backend should now be running on `http://localhost:8000`

## Step 2: Frontend Setup

Open a new terminal:

```bash
cd frontend

# Install dependencies
npm install

# Create .env.local file
echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > .env.local

# Start frontend server
npm run dev
```

Frontend should now be running on `http://localhost:3000`

## Step 3: Test the System

1. Open browser to `http://localhost:3000`
2. Enter a User ID (e.g., "test_user_001")
3. Click "Enroll Identity"
4. Click "Initialize Camera & Microphone" and allow permissions
5. Click "Start Enrollment"
6. Speak the 3 phrases when prompted
7. Wait for enrollment confirmation

## Step 4: Make a Payment

1. Enter the same User ID
2. Click "Make Payment"
3. Enter amount (e.g., 1000) and item description (e.g., "jacket")
4. Click "Initialize Camera & Microphone" if not already done
5. Click "Start Payment"
6. Listen to the AI prompt, then repeat the confirmation phrase
7. Payment will be processed based on identity verification

## Troubleshooting

### Backend Issues

- **Import errors**: Make sure virtual environment is activated and dependencies are installed
- **Port already in use**: Change PORT in .env file
- **Media decode errors**: Ensure video/audio codecs are supported (WebM format)

### Frontend Issues

- **Camera/mic not working**: Check browser permissions, ensure HTTPS in production
- **API connection errors**: Verify NEXT_PUBLIC_API_URL matches backend URL
- **Build errors**: Run `npm install` again, check Node.js version

### Common Issues

- **Identity not found**: Make sure to enroll before making payments
- **Verification fails**: Ensure good lighting, clear audio, and speak the exact phrase
- **Score too low**: Try again with better conditions (lighting, audio quality)

## Next Steps

1. **Configure external APIs**: Update `AntiSpoofChecker` and `DeepfakeChecker` in `backend/app/engines/enrollment_engine.py`
2. **Customize phrases**: Modify enrollment phrases in `frontend/components/EnrollmentFlow.tsx`
3. **Adjust thresholds**: Update identity score thresholds in backend `.env` file
4. **Add authentication**: Implement user authentication before enrollment/payment
5. **Production deployment**: Configure HTTPS, set up proper storage, add monitoring
