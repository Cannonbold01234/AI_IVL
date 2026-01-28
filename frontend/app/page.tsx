'use client'

import { useState } from 'react'
import EnrollmentFlow from '@/components/EnrollmentFlow'
import PaymentFlow from '@/components/PaymentFlow'

export default function Home() {
  const [mode, setMode] = useState<'enroll' | 'payment' | null>(null)
  const [userId, setUserId] = useState('')

  if (!mode) {
    return (
      <div className="container">
        <h1>Biometric Payment System</h1>
        <p style={{ marginBottom: '24px', color: '#666' }}>
          Secure biometric identity verification for laptop-based payments
        </p>
        
        <div className="input-group">
          <label htmlFor="userId">User ID:</label>
          <input
            id="userId"
            type="text"
            value={userId}
            onChange={(e) => setUserId(e.target.value)}
            placeholder="Enter your user ID"
          />
        </div>

        <div style={{ marginTop: '24px' }}>
          <button
            onClick={() => setMode('enroll')}
            disabled={!userId.trim()}
          >
            Enroll Identity
          </button>
          <button
            onClick={() => setMode('payment')}
            disabled={!userId.trim()}
            className="secondary"
          >
            Make Payment
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="container">
      <button
        onClick={() => {
          setMode(null)
          setUserId('')
        }}
        className="secondary"
        style={{ marginBottom: '20px' }}
      >
        ← Back
      </button>

      {mode === 'enroll' && <EnrollmentFlow userId={userId} />}
      {mode === 'payment' && <PaymentFlow userId={userId} />}
    </div>
  )
}
