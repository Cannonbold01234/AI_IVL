'use client'

import { useEffect, useRef, useState } from 'react'
import {
  getMediaStreams,
  releaseMediaStreams,
  createAudioWaveform,
} from '@/lib/mediaCapture'

interface MediaCaptureProps {
  onStreamsReady: (streams: { videoStream: MediaStream; audioStream: MediaStream }) => void
  children: React.ReactNode
}

export default function MediaCapture({ onStreamsReady, children }: MediaCaptureProps) {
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

  const initializeMedia = async () => {
    try {
      const streams = await getMediaStreams()
      setVideoStream(streams.videoStream)
      setAudioStream(streams.audioStream)

      if (videoRef.current) {
        videoRef.current.srcObject = streams.videoStream
      }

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

      onStreamsReady(streams)
    } catch (error) {
      console.error('Error accessing media:', error)
      throw error
    }
  }

  return (
    <>
      <div className="video-container">
        <video ref={videoRef} autoPlay muted playsInline />
      </div>

      <div className="waveform-container">
        <canvas ref={canvasRef} style={{ width: '100%', height: '60px' }} />
      </div>

      {!videoStream && (
        <button onClick={initializeMedia}>Initialize Camera & Microphone</button>
      )}

      {children}
    </>
  )
}
