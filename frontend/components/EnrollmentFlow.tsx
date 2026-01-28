'use client'

import { useState, useRef, useEffect } from 'react'
import { enrollIdentity, FaceCapture, PhraseCapture } from '@/lib/api'
import {
  captureVideo,
  captureAudioWithTimestamps,
  blobToBase64,
  createAudioWaveform,
} from '@/lib/mediaCapture'
import MediaCapture from './MediaCapture'

interface EnrollmentFlowProps {
  userId: string
}

const ENROLLMENT_PHRASES = [
  'Buy this one rupee test item',
  'Approve payment',
  'Yes, pay now',
]

const FACE_POSES = [
  { type: 'frontal' as const, instruction: 'Please look straight at the camera.' },
  { type: 'right' as const, instruction: 'Please turn your face slightly to the right.' },
  { type: 'left' as const, instruction: 'Please turn your face slightly to the left.' },
]

export default function EnrollmentFlow({ userId }: EnrollmentFlowProps) {
  const [status, setStatus] = useState<string>('')
  const [isCapturing, setIsCapturing] = useState(false)
  const [currentStep, setCurrentStep] = useState<'idle' | 'face' | 'phrase'>('idle')
  const [currentFaceIndex, setCurrentFaceIndex] = useState(0)
  const [currentPhraseIndex, setCurrentPhraseIndex] = useState(0)
  const [videoStream, setVideoStream] = useState<MediaStream | null>(null)
  const [audioStream, setAudioStream] = useState<MediaStream | null>(null)
  const [faceConfirmed, setFaceConfirmed] = useState(false)
  const [isSpeaking, setIsSpeaking] = useState(false)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const waveformCleanupRef = useRef<(() => void) | null>(null)

  const handleStreamsReady = (streams: { videoStream: MediaStream; audioStream: MediaStream }) => {
    setVideoStream(streams.videoStream)
    setAudioStream(streams.audioStream)
    setStatus('Ready. Click "Start Enrollment" to begin.')
  }

  const speakText = (text: string): Promise<void> => {
    return new Promise((resolve) => {
      if ('speechSynthesis' in window) {
        const utterance = new SpeechSynthesisUtterance(text)
        utterance.lang = 'en-US'
        utterance.rate = 0.9
        utterance.pitch = 1.0
        
        utterance.onend = () => {
          resolve()
        }
        
        utterance.onerror = () => {
          resolve() // Resolve even on error to continue flow
        }
        
        window.speechSynthesis.speak(utterance)
      } else {
        // Fallback: just wait
        setTimeout(resolve, 2000)
      }
    })
  }

  const detectSpeechOnset = async (
    audioStream: MediaStream,
    maxWaitTime: number = 5000
  ): Promise<{ startTime: number; audioBlob: Blob }> => {
    return new Promise((resolve, reject) => {
      const audioContext = new (window.AudioContext || (window as any).webkitAudioContext)()
      const source = audioContext.createMediaStreamSource(audioStream)
      const analyser = audioContext.createAnalyser()
      source.connect(analyser)
      
      analyser.fftSize = 256
      const bufferLength = analyser.frequencyBinCount
      const dataArray = new Uint8Array(bufferLength)
      
      const mediaRecorder = new MediaRecorder(audioStream, {
        mimeType: 'audio/webm',
      })
      
      const chunks: Blob[] = []
      const startTime = performance.now() / 1000
      let speechDetected = false
      
      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunks.push(event.data)
        }
      }
      
      mediaRecorder.onstop = () => {
        const blob = new Blob(chunks, { type: 'audio/webm' })
        source.disconnect()
        audioContext.close()
        resolve({ startTime, audioBlob: blob })
      }
      
      mediaRecorder.start()
      
      const checkSpeech = () => {
        analyser.getByteFrequencyData(dataArray)
        const average = dataArray.reduce((a, b) => a + b) / bufferLength
        
        // Threshold for speech detection
        if (average > 30 && !speechDetected) {
          speechDetected = true
          setIsSpeaking(true)
        }
        
        if (speechDetected && average < 20) {
          // Speech ended
          mediaRecorder.stop()
          setIsSpeaking(false)
          return
        }
        
        if (performance.now() / 1000 - startTime < maxWaitTime / 1000) {
          requestAnimationFrame(checkSpeech)
        } else {
          // Timeout
          mediaRecorder.stop()
          setIsSpeaking(false)
        }
      }
      
      checkSpeech()
    })
  }

  const performEnrollment = async () => {
    if (!videoStream || !audioStream) {
      setStatus('Please initialize camera and microphone first.')
      return
    }

    setIsCapturing(true)
    setStatus('Starting enrollment...')

    try {
      const faceCaptures: FaceCapture[] = []
      const phraseCaptures: PhraseCapture[] = []

      // STEP 1: Guided Face Capture (3 poses)
      setCurrentStep('face')
      for (let i = 0; i < FACE_POSES.length; i++) {
        const pose = FACE_POSES[i]
        setCurrentFaceIndex(i)
        setFaceConfirmed(false)
        
        // Speak instruction via TTS
        setStatus(`Step ${i + 1}/3: ${pose.instruction}`)
        const promptStartTime = performance.now() / 1000
        
        // Start camera slightly before TTS ends (estimate 80% through)
        const speakPromise = speakText(pose.instruction)
        const earlyStartPromise = new Promise((resolve) => 
          setTimeout(resolve, 800) // Start 800ms into speech (rough estimate)
        )
        
        await Promise.all([speakPromise, earlyStartPromise])
        
        const promptEndTime = performance.now() / 1000
        
        // Capture video (camera already started)
        setStatus('Capturing face...')
        const captureStartTime = performance.now() / 1000
        const videoBlob = await captureVideo(videoStream, 2000) // 2 seconds max
        const captureEndTime = performance.now() / 1000
        
        // Show green confirmation
        setFaceConfirmed(true)
        await new Promise((resolve) => setTimeout(resolve, 500))
        
        const videoData = await blobToBase64(videoBlob)
        
        faceCaptures.push({
          pose_type: pose.type,
          video_data: videoData,
          prompt_end_time: promptEndTime,
          capture_start_time: captureStartTime,
          capture_end_time: captureEndTime,
        })
      }

      // STEP 2: Guided Phrase Capture (3 phrases)
      setCurrentStep('phrase')
      setFaceConfirmed(false)
      
      for (let i = 0; i < ENROLLMENT_PHRASES.length; i++) {
        const phrase = ENROLLMENT_PHRASES[i]
        setCurrentPhraseIndex(i)
        setIsSpeaking(false)
        
        // Speak instruction via TTS
        const instruction = `Please say: ${phrase}`
        setStatus(`Phrase ${i + 1}/3: ${instruction}`)
        const promptStartTime = performance.now() / 1000
        
        // Start camera + mic slightly before TTS ends
        const speakPromise = speakText(instruction)
        const earlyStartPromise = new Promise((resolve) => 
          setTimeout(resolve, 1000) // Start 1s into speech
        )
        
        await Promise.all([speakPromise, earlyStartPromise])
        
        const promptEndTime = performance.now() / 1000
        
        // Show waveform during speech
        if (canvasRef.current && audioStream) {
          const audioContext = new (window.AudioContext || (window as any).webkitAudioContext)()
          const cleanup = createAudioWaveform(audioContext, audioStream, canvasRef.current)
          waveformCleanupRef.current = cleanup
        }
        
        // Wait for speech onset, then capture
        setStatus('Listening...')
        const speechResult = await detectSpeechOnset(audioStream, 5000)
        
        // Capture video and audio from speech onset
        const captureStartTime = speechResult.startTime
        const [videoBlob, audioResult] = await Promise.all([
          captureVideo(videoStream, 5000), // 5 seconds max
          captureAudioWithTimestamps(audioStream, 5000),
        ])
        
        const captureEndTime = audioResult.timestamps.endTime
        
        // Cleanup waveform
        if (waveformCleanupRef.current) {
          waveformCleanupRef.current()
          waveformCleanupRef.current = null
        }
        
        setIsSpeaking(false)
        
        const videoData = await blobToBase64(videoBlob)
        const audioData = await blobToBase64(audioResult.blob)
        
        phraseCaptures.push({
          phrase_text: phrase,
          video_data: videoData,
          audio_data: audioData,
          prompt_end_time: promptEndTime,
          capture_start_time: captureStartTime,
          capture_end_time: captureEndTime,
        })
        
        // Small delay between phrases
        if (i < ENROLLMENT_PHRASES.length - 1) {
          await new Promise((resolve) => setTimeout(resolve, 500))
        }
      }

      setStatus('Processing enrollment data...')

      // Send to backend using guided mode
      const result = await enrollIdentity({
        face_captures: faceCaptures,
        phrase_captures: phraseCaptures,
        user_id: userId,
      })

      if (result.success) {
        setStatus(`Enrollment successful! Identity expires at: ${result.expires_at}`)
        setIsCapturing(false)
        setCurrentStep('idle')
        setCurrentFaceIndex(0)
        setCurrentPhraseIndex(0)
      } else {
        setStatus(`Enrollment failed: ${result.message}`)
        setIsCapturing(false)
      }
    } catch (error: any) {
      let errorMessage = 'Unknown error occurred'
      if (error.response) {
        errorMessage = error.response.data?.detail || error.response.data?.message || error.response.statusText || `Server error: ${error.response.status}`
      } else if (error.request) {
        errorMessage = 'No response from server. Please check if the backend is running.'
      } else {
        errorMessage = error.message || String(error)
      }
      setStatus(`Enrollment error: ${errorMessage}`)
      setIsCapturing(false)
      console.error('Enrollment error details:', error)
    }
  }

  useEffect(() => {
    return () => {
      if (waveformCleanupRef.current) {
        waveformCleanupRef.current()
      }
    }
  }, [])

  return (
    <div>
      <h2>Enroll Your Identity</h2>
      <p style={{ marginBottom: '20px', color: '#666' }}>
        You will be guided through face capture (3 poses) and voice capture (3 phrases).
      </p>

      <MediaCapture onStreamsReady={handleStreamsReady}>
        {videoStream && !isCapturing && (
          <button onClick={performEnrollment}>Start Enrollment</button>
        )}

        {isCapturing && currentStep === 'face' && (
          <div>
            <div
              className="prompt-text"
              style={{
                border: faceConfirmed ? '3px solid #22c55e' : '3px solid transparent',
                borderRadius: '8px',
                padding: '10px',
                backgroundColor: faceConfirmed ? '#f0fdf4' : 'transparent',
                transition: 'all 0.3s',
              }}
            >
              <strong>
                {faceConfirmed ? '✓ Face captured!' : FACE_POSES[currentFaceIndex].instruction}
              </strong>
            </div>
          </div>
        )}

        {isCapturing && currentStep === 'phrase' && (
          <div>
            <div className="prompt-text">
              <strong>Say this phrase:</strong>
              <br />
              "{ENROLLMENT_PHRASES[currentPhraseIndex]}"
            </div>
            {isSpeaking && (
              <canvas
                ref={canvasRef}
                style={{
                  width: '100%',
                  height: '60px',
                  marginTop: '10px',
                  border: '1px solid #e5e7eb',
                  borderRadius: '4px',
                }}
              />
            )}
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
      </MediaCapture>
    </div>
  )
}
