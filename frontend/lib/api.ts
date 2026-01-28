import axios from 'axios'

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

const api = axios.create({
  baseURL: `${API_URL}/api`,
  headers: {
    'Content-Type': 'application/json',
  },
})

export interface EnrollmentRequest {
  video_data: string
  audio_data: string
  phrase_texts: string[]
  prompt_end_time: number
  capture_start_time: number
  capture_end_time: number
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
