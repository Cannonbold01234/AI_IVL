'use client'

import { useState } from 'react'
import { verifyPayment } from '@/lib/api'
import {
  captureVideo,
  captureAudioWithTimestamps,
  blobToBase64,
} from '@/lib/mediaCapture'
import MediaCapture from './MediaCapture'

interface PaymentFlowProps {
  userId: string
}

export default function PaymentFlow({ userId }: PaymentFlowProps) {
  const [amount, setAmount] = useState('')
  const [itemDescription, setItemDescription] = useState('')
  const [status, setStatus] = useState<string>('')
  const [isCapturing, setIsCapturing] = useState(false)
  const [isSpeaking, setIsSpeaking] = useState(false)
  const [videoStream, setVideoStream] = useState<MediaStream | null>(null)
  const [audioStream, setAudioStream] = useState<MediaStream | null>(null)
  const [expectedPhrase, setExpectedPhrase] = useState('')

  const handleStreamsReady = (streams: { videoStream: MediaStream; audioStream: MediaStream }) => {
    setVideoStream(streams.videoStream)
    setAudioStream(streams.audioStream)
    setStatus('Ready. Fill in payment details and click "Start Payment".')
  }

  const generatePhrase = (amount: number, description: string): string => {
    // Convert amount to words (simplified)
    const amountWords = amount.toLocaleString('en-IN', {
      style: 'currency',
      currency: 'INR',
      maximumFractionDigits: 0,
    })
    return `Buy this ${amountWords.replace('₹', '').replace(/,/g, '')} rupees ${description}`
  }

  const speakPhrase = (phrase: string): Promise<void> => {
    return new Promise((resolve) => {
      if ('speechSynthesis' in window) {
        const utterance = new SpeechSynthesisUtterance(phrase)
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

  const processPayment = async () => {
    if (!videoStream || !audioStream) {
      setStatus('Please initialize camera and microphone first.')
      return
    }

    const paymentAmount = parseInt(amount)
    if (!paymentAmount || paymentAmount <= 0) {
      setStatus('Please enter a valid amount.')
      return
    }

    if (!itemDescription.trim()) {
      setStatus('Please enter an item description.')
      return
    }

    setIsCapturing(true)
    setStatus('Preparing payment verification...')

    try {
      // Generate expected phrase
      const phrase = generatePhrase(paymentAmount, itemDescription)
      setExpectedPhrase(phrase)

      // AI speaks first via TTS
      setStatus('AI is speaking the confirmation phrase...')
      const promptStartTime = performance.now() / 1000

      // Start camera + mic slightly before TTS ends (estimate 80% through)
      const speakPromise = speakPhrase(
        `To confirm payment for this ${itemDescription}, please say: ${phrase}`
      )
      const earlyStartPromise = new Promise((resolve) => 
        setTimeout(resolve, 1500) // Start 1.5s into speech (rough estimate)
      )
      
      await Promise.all([speakPromise, earlyStartPromise])

      const promptEndTime = performance.now() / 1000
      setStatus('Please say the confirmation phrase now.')
      setIsSpeaking(true)

      // Wait for speech onset, then capture
      // Use Web Audio timestamps for precise timing
      const captureStartTime = performance.now() / 1000

      // Capture video and audio simultaneously with Web Audio timestamps
      const [videoBlob, audioResult] = await Promise.all([
        captureVideo(videoStream, 5000), // 5 seconds max
        captureAudioWithTimestamps(audioStream, 5000),
      ])

      // Use Web Audio timestamps for precise timing
      const captureEndTime = audioResult.timestamps.endTime
      const audioContextDuration = audioResult.timestamps.audioContextTime
      setIsSpeaking(false)

      setStatus('Processing verification...')

      // Convert to base64
      const videoData = await blobToBase64(videoBlob)
      const audioData = await blobToBase64(audioResult.blob)

      // Send to backend
      const result = await verifyPayment({
        amount: paymentAmount,
        merchant_id: 'MERCHANT_001',
        item_description: itemDescription,
        user_id: userId,
        video_data: videoData,
        audio_data: audioData,
        phrase_text: phrase,
        prompt_end_time: promptEndTime,
        capture_start_time: captureStartTime,
        capture_end_time: captureEndTime,
      })

      if (result.success) {
        setStatus(
          `Payment successful! Payment ID: ${result.payment_id}. Score: ${(
            (result.identity_score || 0) * 100
          ).toFixed(1)}%`
        )
        setIsCapturing(false)
        // Reset form
        setAmount('')
        setItemDescription('')
      } else if (result.requires_retry) {
        setStatus(
          `Verification score is borderline. Please try again. Score: ${(
            (result.identity_score || 0) * 100
          ).toFixed(1)}%`
        )
        setIsCapturing(false)
      } else {
        setStatus(`Payment failed: ${result.message}`)
        setIsCapturing(false)
      }
    } catch (error) {
      setStatus(`Payment error: ${error}`)
      setIsCapturing(false)
      setIsSpeaking(false)
    }
  }

  return (
    <div>
      <h2>Make a Payment</h2>

      <div className="input-group">
        <label htmlFor="amount">Amount (₹):</label>
        <input
          id="amount"
          type="number"
          value={amount}
          onChange={(e) => setAmount(e.target.value)}
          placeholder="Enter amount"
          disabled={isCapturing}
        />
      </div>

      <div className="input-group">
        <label htmlFor="description">Item Description:</label>
        <input
          id="description"
          type="text"
          value={itemDescription}
          onChange={(e) => setItemDescription(e.target.value)}
          placeholder="e.g., jacket, phone, book"
          disabled={isCapturing}
        />
      </div>

      <MediaCapture onStreamsReady={handleStreamsReady}>
        {videoStream && !isCapturing && (
          <button onClick={processPayment} disabled={!amount || !itemDescription}>
            Start Payment
          </button>
        )}

        {isSpeaking && expectedPhrase && (
          <div className="prompt-text">
            <strong>Say this phrase:</strong>
            <br />
            "{expectedPhrase}"
          </div>
        )}

        {status && (
          <div
            className={`status ${
              status.includes('successful')
                ? 'success'
                : status.includes('failed') || status.includes('Error')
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
