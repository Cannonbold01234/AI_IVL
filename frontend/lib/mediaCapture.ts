/**
 * Media capture utilities for webcam and microphone.
 * Optimized for laptop-first, performance-first approach.
 */

export interface MediaStreams {
  videoStream: MediaStream
  audioStream: MediaStream
}

let cachedStreams: MediaStreams | null = null

export async function getMediaStreams(): Promise<MediaStreams> {
  // Reuse cached streams if available
  if (cachedStreams) {
    return cachedStreams
  }

  try {
    const videoStream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 640 },
        height: { ideal: 480 },
        facingMode: 'user',
      },
    })

    const audioStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        sampleRate: 16000,
      },
    })

    cachedStreams = { videoStream, audioStream }
    return cachedStreams
  } catch (error) {
    console.error('Error accessing media devices:', error)
    throw error
  }
}

export function releaseMediaStreams() {
  if (cachedStreams) {
    cachedStreams.videoStream.getTracks().forEach((track) => track.stop())
    cachedStreams.audioStream.getTracks().forEach((track) => track.stop())
    cachedStreams = null
  }
}

export async function captureVideo(
  stream: MediaStream,
  duration: number
): Promise<Blob> {
  return new Promise((resolve, reject) => {
    const mediaRecorder = new MediaRecorder(stream, {
      mimeType: 'video/webm;codecs=vp8',
    })

    const chunks: Blob[] = []

    mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) {
        chunks.push(event.data)
      }
    }

    mediaRecorder.onstop = () => {
      const blob = new Blob(chunks, { type: 'video/webm' })
      resolve(blob)
    }

    mediaRecorder.onerror = (error) => {
      reject(error)
    }

    mediaRecorder.start()

    setTimeout(() => {
      mediaRecorder.stop()
    }, duration)
  })
}

export interface AudioCaptureResult {
  blob: Blob
  timestamps: {
    startTime: number
    endTime: number
    audioContextTime: number
  }
}

export async function captureAudio(
  stream: MediaStream,
  duration: number
): Promise<Blob> {
  const result = await captureAudioWithTimestamps(stream, duration)
  return result.blob
}

export async function captureAudioWithTimestamps(
  stream: MediaStream,
  duration: number
): Promise<AudioCaptureResult> {
  return new Promise((resolve, reject) => {
    // Create AudioContext for precise timing
    const audioContext = new (window.AudioContext ||
      (window as any).webkitAudioContext)()
    
    const source = audioContext.createMediaStreamSource(stream)
    const mediaRecorder = new MediaRecorder(stream, {
      mimeType: 'audio/webm',
    })

    const chunks: Blob[] = []
    const startTime = audioContext.currentTime
    const startTimestamp = performance.now()

    mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) {
        chunks.push(event.data)
      }
    }

    mediaRecorder.onstop = () => {
      const endTimestamp = performance.now()
      const endTime = audioContext.currentTime
      
      const blob = new Blob(chunks, { type: 'audio/webm' })
      
      // Cleanup
      source.disconnect()
      audioContext.close()
      
      resolve({
        blob,
        timestamps: {
          startTime: startTimestamp / 1000, // Convert to seconds
          endTime: endTimestamp / 1000,
          audioContextTime: endTime - startTime, // Audio context time in seconds
        },
      })
    }

    mediaRecorder.onerror = (error) => {
      source.disconnect()
      audioContext.close()
      reject(error)
    }

    mediaRecorder.start()

    setTimeout(() => {
      mediaRecorder.stop()
    }, duration)
  })
}

export function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onloadend = () => {
      const base64 = (reader.result as string).split(',')[1]
      resolve(base64)
    }
    reader.onerror = reject
    reader.readAsDataURL(blob)
  })
}

export function createAudioWaveform(
  audioContext: AudioContext,
  stream: MediaStream,
  canvas: HTMLCanvasElement
): () => void {
  const analyser = audioContext.createAnalyser()
  const source = audioContext.createMediaStreamSource(stream)
  source.connect(analyser)

  analyser.fftSize = 256
  const bufferLength = analyser.frequencyBinCount
  const dataArray = new Uint8Array(bufferLength)

  const canvasCtx = canvas.getContext('2d')
  if (!canvasCtx) {
    return () => {}
  }

  canvas.width = canvas.offsetWidth
  canvas.height = canvas.offsetHeight

  const barWidth = canvas.width / bufferLength
  let animationFrameId: number

  const draw = () => {
    animationFrameId = requestAnimationFrame(draw)

    analyser.getByteFrequencyData(dataArray)

    canvasCtx.fillStyle = '#f8f9fa'
    canvasCtx.fillRect(0, 0, canvas.width, canvas.height)

    let x = 0
    for (let i = 0; i < bufferLength; i++) {
      const barHeight = (dataArray[i] / 255) * canvas.height * 0.8

      canvasCtx.fillStyle = '#667eea'
      canvasCtx.fillRect(x, canvas.height - barHeight, barWidth, barHeight)

      x += barWidth + 1
    }
  }

  draw()

  return () => {
    cancelAnimationFrame(animationFrameId)
    source.disconnect()
  }
}
