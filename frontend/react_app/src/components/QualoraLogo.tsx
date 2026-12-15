interface QualoraLogoProps {
  size?: number
}

export function QualoraLogo({ size = 36 }: QualoraLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="qualoraGrad" x1="4" y1="4" x2="36" y2="36" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#06b6d4" />
          <stop offset="55%" stopColor="#3b82f6" />
          <stop offset="100%" stopColor="#6366f1" />
        </linearGradient>
      </defs>
      <path
        d="M20 2.5L35 11.2V28.8L20 37.5L5 28.8V11.2L20 2.5Z"
        fill="#0b1220"
        stroke="url(#qualoraGrad)"
        strokeWidth="2.2"
      />
      <circle cx="20" cy="20" r="8.2" stroke="#38bdf8" strokeWidth="2.2" />
      <path d="M24.8 24.8L30.5 30.5" stroke="#06b6d4" strokeWidth="2.6" strokeLinecap="round" />
      <circle cx="20" cy="20" r="2.8" fill="#38bdf8" />
    </svg>
  )
}
