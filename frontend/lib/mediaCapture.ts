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

/**
 * Combine multiple audio blobs into a single audio blob.
 * Uses Web Audio API to decode, concatenate, and re-encode audio.
 */
export async function combineAudioBlobs(blobs: Blob[]): Promise<Blob> {
  if (blobs.length === 0) {
    throw new Error('No audio blobs to combine')
  }
  
  // Filter out empty blobs
  const validBlobs = blobs.filter(blob => blob.size > 0)
  if (validBlobs.length === 0) {
    throw new Error('All audio blobs are empty')
  }
  
  if (validBlobs.length === 1) {
    return validBlobs[0]
  }

  const audioContext = new (window.AudioContext ||
    (window as any).webkitAudioContext)()

  try {
    // Decode all audio blobs to AudioBuffers
    const audioBuffers: AudioBuffer[] = []
    for (let i = 0; i < validBlobs.length; i++) {
      const blob = validBlobs[i]
      try {
        const arrayBuffer = await blob.arrayBuffer()
        if (arrayBuffer.byteLength === 0) {
          console.warn(`Audio blob ${i + 1} is empty, skipping`)
          continue
        }
        const audioBuffer = await audioContext.decodeAudioData(arrayBuffer)
        if (audioBuffer.length === 0) {
          console.warn(`Audio blob ${i + 1} decoded to empty buffer, skipping`)
          continue
        }
        audioBuffers.push(audioBuffer)
      } catch (error) {
        console.error(`Error decoding audio blob ${i + 1}:`, error)
        // Try to continue with other blobs
        continue
      }
    }
    
    if (audioBuffers.length === 0) {
      throw new Error('Failed to decode any audio blobs. Please check your microphone and try again.')
    }

    // Calculate total length
    const sampleRate = audioBuffers[0].sampleRate
    const numberOfChannels = audioBuffers[0].numberOfChannels
    let totalLength = 0
    for (const buffer of audioBuffers) {
      totalLength += buffer.length
      // Add a small silence gap between phrases (0.1 seconds)
      totalLength += Math.floor(sampleRate * 0.1)
    }

    // Create combined buffer
    const combinedBuffer = audioContext.createBuffer(
      numberOfChannels,
      totalLength,
      sampleRate
    )

    // Copy audio data into combined buffer
    let offset = 0
    for (const buffer of audioBuffers) {
      for (let channel = 0; channel < numberOfChannels; channel++) {
        const channelData = combinedBuffer.getChannelData(channel)
        const sourceData = buffer.getChannelData(channel)
        channelData.set(sourceData, offset)
      }
      offset += buffer.length
      // Add silence gap
      offset += Math.floor(sampleRate * 0.1)
    }

    // Convert AudioBuffer back to WAV blob
    const wav = audioBufferToWav(combinedBuffer)
    return new Blob([wav], { type: 'audio/wav' })
  } finally {
    audioContext.close()
  }
}

/**
 * Convert AudioBuffer to WAV format.
 */
function audioBufferToWav(buffer: AudioBuffer): ArrayBuffer {
  const length = buffer.length
  const numberOfChannels = buffer.numberOfChannels
  const sampleRate = buffer.sampleRate
  const bytesPerSample = 2 // 16-bit
  const blockAlign = numberOfChannels * bytesPerSample
  const byteRate = sampleRate * blockAlign
  const dataSize = length * blockAlign
  const bufferSize = 44 + dataSize

  const arrayBuffer = new ArrayBuffer(bufferSize)
  const view = new DataView(arrayBuffer)

  // WAV header
  const writeString = (offset: number, string: string) => {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i))
    }
  }

  writeString(0, 'RIFF')
  view.setUint32(4, bufferSize - 8, true)
  writeString(8, 'WAVE')
  writeString(12, 'fmt ')
  view.setUint32(16, 16, true) // fmt chunk size
  view.setUint16(20, 1, true) // audio format (1 = PCM)
  view.setUint16(22, numberOfChannels, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, byteRate, true)
  view.setUint16(32, blockAlign, true)
  view.setUint16(34, 16, true) // bits per sample
  writeString(36, 'data')
  view.setUint32(40, dataSize, true)

  // Write audio data
  let offset = 44
  for (let i = 0; i < length; i++) {
    for (let channel = 0; channel < numberOfChannels; channel++) {
      const sample = Math.max(-1, Math.min(1, buffer.getChannelData(channel)[i]))
      view.setInt16(offset, sample * 0x7fff, true)
      offset += 2
    }
  }

  return arrayBuffer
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
