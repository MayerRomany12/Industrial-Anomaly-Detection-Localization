interface QualoraLogoProps {
  size?: number
}

export function QualoraLogo({ size = 34 }: QualoraLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 36 36"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <rect
        x="1.5"
        y="1.5"
        width="33"
        height="33"
        rx="6"
        fill="#1a1c1f"
        stroke="#32363c"
        strokeWidth="1.5"
      />
      <circle cx="17.5" cy="17.5" r="7.5" stroke="#eceef0" strokeWidth="2.4" />
      <path d="M22.5 22.5L28 28" stroke="#e86f2c" strokeWidth="2.8" strokeLinecap="square" />
      <rect x="16" y="16" width="3" height="3" fill="#e86f2c" />
    </svg>
  )
}
