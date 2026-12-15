import { useEffect, useRef, useState } from 'react'

interface AnimatedNumberProps {
  value: number | null | undefined
  decimals?: number
  suffix?: string
  placeholder?: string
  durationMs?: number
}

export function AnimatedNumber({
  value,
  decimals = 0,
  suffix = '',
  placeholder = '—',
  durationMs = 460,
}: AnimatedNumberProps) {
  const [display, setDisplay] = useState<number>(value ?? 0)
  const prevRef = useRef<number>(value ?? 0)

  useEffect(() => {
    if (value === null || value === undefined || Number.isNaN(value)) return
    const startVal = prevRef.current
    const endVal = value
    if (Math.abs(endVal - startVal) < 1e-6) {
      setDisplay(endVal)
      prevRef.current = endVal
      return
    }

    let rafId = 0
    const startTime = performance.now()

    const step = (now: number) => {
      const t = Math.min(1, (now - startTime) / durationMs)
      const eased = 1 - Math.pow(1 - t, 3)
      const current = startVal + (endVal - startVal) * eased
      setDisplay(current)
      if (t < 1) {
        rafId = requestAnimationFrame(step)
      } else {
        prevRef.current = endVal
      }
    }

    rafId = requestAnimationFrame(step)
    return () => cancelAnimationFrame(rafId)
  }, [value, durationMs])

  if (value === null || value === undefined || Number.isNaN(value)) {
    return <>{placeholder}</>
  }

  return (
    <>
      {display.toFixed(decimals)}
      {suffix}
    </>
  )
}
