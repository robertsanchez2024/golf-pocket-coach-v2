import type { ReactNode } from 'react'
import type { SwingMetric } from '../types'
import type { ShownLines } from './MeasuredPicture'
import { Card, CardButton, MetricText } from './MetricCard'

/** How many grey cards to show while waiting. It stays at 4, even if there are more angles. */
const SKELETONS = 4

interface MetricCardsProps {
  /** Missing while the angles are still being measured. */
  metrics?: SwingMetric[]
  /** Whether to draw the grey skeletons. With metrics too, the skeletons fade into the cards. */
  skeletons: boolean
  /** Which lines are on the picture. */
  shown: ShownLines
  onShow: (lines: ShownLines) => void
}

/** The angles, two in a row, and "Show all". Each card is a button that shows its lines on the picture. */
function MetricCards({ metrics, skeletons, shown, onShow }: MetricCardsProps) {
  const cards: ReactNode[] = metrics
    ? [
        ...metrics.map((metric) => (
          <MetricText
            key={metric.zone}
            metric={metric}
            selected={metric.zone === shown}
            onSelect={() => onShow(metric.zone)}
          />
        )),
        <CardButton key="all" selected={shown === 'all'} onSelect={() => onShow('all')}>
          Show all
        </CardButton>,
      ]
    : Array<undefined>(SKELETONS).fill(undefined)

  return (
    <div className="grid grid-cols-2 gap-2">
      {/* Keyed by position, so each skeleton stays on the page and becomes a card. */}
      {cards.map((card, i) => {
        // An even number of angles leaves "Show all" alone on its row. A skeleton is too tall for it.
        const wide = i === cards.length - 1 && i % 2 === 0
        return (
          <Card
            key={i}
            skeleton={skeletons && i < SKELETONS && !wide}
            delay={1000 + i * 100}
            wide={wide}
          >
            {card}
          </Card>
        )
      })}
    </div>
  )
}

export default MetricCards
