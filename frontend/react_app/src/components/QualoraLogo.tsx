interface QualoraLogoProps {
  size?: number
  scanning?: boolean
}

export function QualoraLogo({ size = 38, scanning = false }: QualoraLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className={`qualora-logo-svg ${scanning ? 'is-scanning' : ''}`}
    >
      {/* Outer Hexagonal Chassis */}
      <path
        d="M20 2.5L35 11.2V28.8L20 37.5L5 28.8V11.2L20 2.5Z"
        fill="#0c1424"
        stroke="#3b82f6"
        strokeWidth="2.1"
      />
      {/* Precision Inner Calibration Arc (rotates subtly on hover / scan) */}
      <circle
        className="qualora-logo-ring"
        cx="20"
        cy="20"
        r="11.2"
        stroke="#2563eb"
        strokeWidth="1.2"
        strokeDasharray="10 6"
        opacity="0.75"
      />
      {/* Main Optical Aperture Lens */}
      <circle cx="20" cy="20" r="7.8" stroke="#60a5fa" strokeWidth="2.2" />
      <path d="M24.8 24.8L30.4 30.4" stroke="#3b82f6" strokeWidth="2.6" strokeLinecap="round" />
      <circle cx="20" cy="20" r="2.7" fill="#60a5fa" />
    </svg>
  )
}
