import { useEffect, useRef, useState } from 'react'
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
  const rootRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    document.addEventListener('mousedown', onDocClick)
    return () => document.removeEventListener('mousedown', onDocClick)
  }, [])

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

      {open && (
        <div className="cselect-menu" role="listbox">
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
        </div>
      )}
    </div>
  )
}
