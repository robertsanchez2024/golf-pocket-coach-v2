import { useEffect, useRef } from 'react'

interface ScreenTitleProps {
  children: string
  /** Moves keyboard focus here when the screen appears, since the button that led here is gone. */
  takesFocus?: boolean
}

function ScreenTitle({ children, takesFocus = false }: ScreenTitleProps) {
  const ref = useRef<HTMLHeadingElement>(null)

  useEffect(() => {
    if (takesFocus) ref.current?.focus()
  }, [takesFocus])

  return (
    <h1 ref={ref} tabIndex={-1} className="text-2xl font-semibold outline-none">
      {children}
    </h1>
  )
}

export default ScreenTitle
