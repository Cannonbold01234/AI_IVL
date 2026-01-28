import axios from 'axios'

// Use relative URL so Next.js rewrites can proxy to backend
// Backend runs on port 8001, but appears as /api on port 8000 via Next.js proxy
const API_URL = process.env.NEXT_PUBLIC_API_URL || ''

const api = axios.create({
  baseURL: `${API_URL}/api`,
  headers: {
    'Content-Type': 'application/json',
  },
})

export interface FaceCapture {
  pose_type: 'frontal' | 'right' | 'left'
  video_data: string
  prompt_end_time: number
  capture_start_time: number
  capture_end_time: number
}

export interface PhraseCapture {
  phrase_text: string
  video_data: string
  audio_data: string
  prompt_end_time: number
  capture_start_time: number
  capture_end_time: number
}

export interface EnrollmentRequest {
  // Legacy mode fields
  video_data?: string
  audio_data?: string
  phrase_texts?: string[]
  prompt_end_time?: number
  capture_start_time?: number
  capture_end_time?: number
  // Guided mode fields
  face_captures?: FaceCapture[]
  phrase_captures?: PhraseCapture[]
  user_id: string
}

export interface PaymentRequest {
  amount: number
  merchant_id: string
  item_description: string
  user_id: string
  video_data?: string
  audio_data?: string
  phrase_text: string
  prompt_end_time: number
  capture_start_time: number
  capture_end_time: number
}

export interface PaymentResponse {
  success: boolean
  payment_id?: string
  message: string
  identity_score?: number
  requires_retry: boolean
  retry_reason?: string
}

export const enrollIdentity = async (data: EnrollmentRequest) => {
  const response = await api.post('/enroll', data)
  return response.data
}

export const verifyPayment = async (data: PaymentRequest) => {
  const response = await api.post<PaymentResponse>('/verify', data)
  return response.data
}
