'use client'

import { useState, useEffect, useRef } from 'react'
import { enrollIdentity } from '@/lib/api'
import {
  getMediaStreams,
  releaseMediaStreams,
  captureVideo,
  captureAudioWithTimestamps,
  blobToBase64,
  createAudioWaveform,
  combineAudioBlobs,
} from '@/lib/mediaCapture'

interface EnrollmentFlowProps {
  userId: string
}

const ENROLLMENT_PHRASES = [
  'Buy this one rupee test item',
  'Approve payment',
  'Yes, pay now',
]

export default function EnrollmentFlow({ userId }: EnrollmentFlowProps) {
  const [status, setStatus] = useState<string>('')
  const [isCapturing, setIsCapturing] = useState(false)
  const [currentPhraseIndex, setCurrentPhraseIndex] = useState(0)
  const [videoStream, setVideoStream] = useState<MediaStream | null>(null)
  const [audioStream, setAudioStream] = useState<MediaStream | null>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const stopWaveformRef = useRef<(() => void) | null>(null)

  useEffect(() => {
    return () => {
      releaseMediaStreams()
      if (audioContextRef.current) {
        audioContextRef.current.close()
      }
      if (stopWaveformRef.current) {
        stopWaveformRef.current()
      }
    }
  }, [])

  const startCapture = async () => {
    try {
      setStatus('Initializing camera and microphone...')
      const streams = await getMediaStreams()
      setVideoStream(streams.videoStream)
      setAudioStream(streams.audioStream)

      if (videoRef.current) {
        videoRef.current.srcObject = streams.videoStream
      }

      // Setup audio waveform visualization
      if (canvasRef.current && streams.audioStream) {
        const audioContext = new (window.AudioContext ||
          (window as any).webkitAudioContext)()
        audioContextRef.current = audioContext
        stopWaveformRef.current = createAudioWaveform(
          audioContext,
          streams.audioStream,
          canvasRef.current
        )
      }

      setStatus('Ready. Click "Start Enrollment" to begin.')
    } catch (error) {
      setStatus(`Error accessing media: ${error}`)
    }
  }

  const performEnrollment = async () => {
    if (!videoStream || !audioStream) {
      setStatus('Please initialize camera and microphone first.')
      return
    }

    setIsCapturing(true)
    setStatus('Starting enrollment...')

    try {
      const videoChunks: Blob[] = []
      const audioChunks: Blob[] = []
      const phraseTexts: string[] = []
      const captureTimes: number[] = []

      // Capture each phrase
      for (let i = 0; i < ENROLLMENT_PHRASES.length; i++) {
        const phrase = ENROLLMENT_PHRASES[i]
        setCurrentPhraseIndex(i)
        setStatus(`Please say: "${phrase}"`)

        // Wait a moment for user to see prompt
        await new Promise((resolve) => setTimeout(resolve, 300))

        // Use Web Audio timestamps for precise timing
        const captureStart = performance.now() / 1000

        // Capture video and audio simultaneously with Web Audio timestamps
        const [videoBlob, audioResult] = await Promise.all([
          captureVideo(videoStream, 2000), // 2 seconds max per phrase
          captureAudioWithTimestamps(audioStream, 2000),
        ])

        const captureEnd = audioResult.timestamps.endTime

        videoChunks.push(videoBlob)
        audioChunks.push(audioResult.blob)
        phraseTexts.push(phrase)
        captureTimes.push(captureStart)

        // Small delay between phrases
        if (i < ENROLLMENT_PHRASES.length - 1) {
          await new Promise((resolve) => setTimeout(resolve, 200))
        }
      }

      setStatus('Processing enrollment data...')

      // Validate audio chunks
      const validAudioChunks = audioChunks.filter(chunk => chunk && chunk.size > 0)
      if (validAudioChunks.length === 0) {
        setStatus('Error: No audio data captured. Please check your microphone and try again.')
        setIsCapturing(false)
        return
      }
      
      if (validAudioChunks.length < ENROLLMENT_PHRASES.length) {
        console.warn(`Only captured ${validAudioChunks.length} out of ${ENROLLMENT_PHRASES.length} audio chunks`)
      }

      // Combine audio chunks properly
      let combinedAudioBlob: Blob
      try {
        combinedAudioBlob = await combineAudioBlobs(validAudioChunks)
      } catch (error: any) {
        console.error('Error combining audio chunks:', error)
        setStatus(`Error processing audio: ${error?.message || error || 'Unknown error'}`)
        setIsCapturing(false)
        return
      }

      // For video, use the first chunk (or combine if needed)
      // In production, you'd want to properly concatenate video chunks
      const combinedVideoBlob = videoChunks[0]

      // Convert to base64
      const videoData = await blobToBase64(combinedVideoBlob)
      const audioData = await blobToBase64(combinedAudioBlob)

      // Send to backend
      const promptEndTime = Date.now() / 1000 - 1 // Approximate
      const captureStartTime = captureTimes[0]
      const captureEndTime = Date.now() / 1000

      const result = await enrollIdentity({
        video_data: videoData,
        audio_data: audioData,
        phrase_texts: phraseTexts,
        prompt_end_time: promptEndTime,
        capture_start_time: captureStartTime,
        capture_end_time: captureEndTime,
        user_id: userId,
      })

      if (result.success) {
        setStatus(`Enrollment successful! Identity expires at: ${result.expires_at}`)
        setIsCapturing(false)
        setCurrentPhraseIndex(-1)
      } else {
        setStatus(`Enrollment failed: ${result.message}`)
        setIsCapturing(false)
      }
    } catch (error: any) {
      // Extract error message from Axios error response
      let errorMessage = 'Unknown error occurred'
      if (error.response) {
        // Server responded with error status
        errorMessage = error.response.data?.detail || error.response.data?.message || error.response.statusText || `Server error: ${error.response.status}`
      } else if (error.request) {
        // Request was made but no response received
        errorMessage = 'No response from server. Please check if the backend is running.'
      } else {
        // Something else happened
        errorMessage = error.message || String(error)
      }
      setStatus(`Enrollment error: ${errorMessage}`)
      setIsCapturing(false)
      console.error('Enrollment error details:', error)
    }
  }

  return (
    <div>
      <h2>Enroll Your Identity</h2>
      <p style={{ marginBottom: '20px', color: '#666' }}>
        You will be asked to speak 3 phrases. This takes about 3-5 seconds.
      </p>

      <div className="video-container">
        <video ref={videoRef} autoPlay muted playsInline />
      </div>

      <div className="waveform-container">
        <canvas ref={canvasRef} style={{ width: '100%', height: '60px' }} />
      </div>

      {!videoStream && (
        <button onClick={startCapture}>Initialize Camera & Microphone</button>
      )}

      {videoStream && !isCapturing && (
        <button onClick={performEnrollment}>Start Enrollment</button>
      )}

      {isCapturing && currentPhraseIndex >= 0 && (
        <div className="prompt-text">
          <strong>Say this phrase:</strong>
          <br />
          "{ENROLLMENT_PHRASES[currentPhraseIndex]}"
        </div>
      )}

      {status && (
        <div
          className={`status ${
            status.includes('successful') || status.includes('Ready')
              ? 'success'
              : status.includes('Error') || status.includes('failed')
              ? 'error'
              : 'info'
          }`}
        >
          {status}
        </div>
      )}

      <ul className="phrase-list">
        {ENROLLMENT_PHRASES.map((phrase, idx) => (
          <li key={idx}>{phrase}</li>
        ))}
      </ul>
    </div>
  )
}
