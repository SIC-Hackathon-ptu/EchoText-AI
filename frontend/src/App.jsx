import { useRef, useState } from 'react'
import { startMic } from './audio/micStreamer'

export default function App() {
  const [listening, setListening] = useState(false)
  const [status, setStatus] = useState(null)
  const [error, setError] = useState('')
  const stopRef = useRef(null)
  const wsRef = useRef(null)

  async function start() {
    setError('')
    try {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      const ws = new WebSocket(`${proto}://${location.host}/ws/listen`)
      ws.binaryType = 'arraybuffer'
      ws.onmessage = (e) => {
        const m = JSON.parse(e.data)
        if (m.type === 'status') setStatus(m)
      }
      await new Promise((resolve, reject) => {
        ws.onopen = resolve
        ws.onerror = () => reject(new Error('Cannot reach the backend'))
      })
      wsRef.current = ws
      stopRef.current = await startMic((buf) => {
        if (ws.readyState === 1) ws.send(buf)
      })
      setListening(true)
    } catch (err) {
      setError(err.message)
    }
  }

  function stop() {
    stopRef.current?.()
    wsRef.current?.close()
    setListening(false)
  }

  return (
    <main style={{ fontFamily: 'sans-serif', padding: 24 }}>
      <h1>EchoText AI</h1>
      <button onClick={listening ? stop : start}>
        {listening ? 'Stop listening' : 'Start listening'}
      </button>
      {error && <p role="alert">{error}</p>}
      {status && (
        <p>
          packet {status.seq} | level {status.rms} | dropped {status.dropped}
        </p>
      )}
    </main>
  )
}