import './globals.css'

export const metadata = {
  title: 'Biometric Payment System',
  description: 'Secure biometric identity verification for payments',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  )
}
