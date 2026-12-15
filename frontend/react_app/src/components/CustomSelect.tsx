import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Check, ChevronDown } from 'lucide-react'

export interface SelectOption {
  value: string
  label: string
  meta?: string
}

interface CustomSelectProps {
  value: string
  options: SelectOption[]
  onChange: (value: string) => void
  ariaLabel?: string
  minWidth?: number
}

export function CustomSelect({
  value,
  options,
  onChange,
  ariaLabel = 'Select option',
  minWidth = 175,
}: CustomSelectProps) {
  const [open, setOpen] = useState(false)
  const [coords, setCoords] = useState<{ top: number; left: number; width: number }>({
    top: 0,
    left: 0,
    width: minWidth,
  })

  const rootRef = useRef<HTMLDivElement | null>(null)
  const menuRef = useRef<HTMLDivElement | null>(null)

  const syncPosition = useCallback(() => {
    if (!rootRef.current) return
    const rect = rootRef.current.getBoundingClientRect()
    setCoords({
      top: rect.bottom + 6,
      left: rect.left,
      width: Math.max(rect.width, minWidth),
    })
  }, [minWidth])

  useLayoutEffect(() => {
    if (!open) return
    syncPosition()
    window.addEventListener('scroll', syncPosition, true)
    window.addEventListener('resize', syncPosition)
    return () => {
      window.removeEventListener('scroll', syncPosition, true)
      window.removeEventListener('resize', syncPosition)
    }
  }, [open, syncPosition])

  useEffect(() => {
    if (!open) return
    const onDocMouseDown = (e: MouseEvent) => {
      const target = e.target as Node
      if (
        rootRef.current &&
        !rootRef.current.contains(target) &&
        (!menuRef.current || !menuRef.current.contains(target))
      ) {
        setOpen(false)
      }
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onDocMouseDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('mousedown', onDocMouseDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  const selected = options.find((o) => o.value === value) || options[0]

  return (
    <div className="cselect" ref={rootRef} style={{ minWidth }}>
      <button
        type="button"
        aria-label={ariaLabel}
        aria-expanded={open}
        className={`cselect-trigger ${open ? 'is-open' : ''}`}
        onClick={() => setOpen((v) => !v)}
      >
        <span className="cselect-label">
          <span>{selected?.label}</span>
          {selected?.meta && <span className="cselect-meta">{selected.meta}</span>}
        </span>
        <ChevronDown
          size={15}
          className="cselect-chevron"
          style={{ transform: open ? 'rotate(180deg)' : 'rotate(0deg)' }}
        />
      </button>

      {open &&
        createPortal(
          <div
            ref={menuRef}
            className="cselect-menu-portal"
            role="listbox"
            style={{
              top: coords.top,
              left: coords.left,
              minWidth: coords.width,
            }}
          >
            {options.map((opt) => {
              const active = opt.value === value
              return (
                <button
                  key={opt.value}
                  type="button"
                  role="option"
                  aria-selected={active}
                  className={`cselect-option ${active ? 'is-selected' : ''}`}
                  onClick={() => {
                    onChange(opt.value)
                    setOpen(false)
                  }}
                >
                  <div className="cselect-opt-text">
                    <span>{opt.label}</span>
                    {opt.meta && <span className="cselect-opt-meta">{opt.meta}</span>}
                  </div>
                  {active && <Check size={14} style={{ color: '#60a5fa', flexShrink: 0 }} />}
                </button>
              )
            })}
          </div>,
          document.body,
        )}
    </div>
  )
}
