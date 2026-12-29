export function SwiGluSvg() {
  return (
    <figure className="specimen specimen--paper" style={{ marginBottom: "var(--space-xl)" }} aria-label="Animated SwiGLU gated feed-forward schematic">
      <svg viewBox="0 0 740 172" width="100%" role="img" aria-label="SwiGLU block splitting 768-dim input into W_gate with SiLU and W_up to 3072 dims, elementwise multiplying, and projecting down to 768">
        {/* Static signal rails */}
        <g fill="none" stroke="var(--color-rule-2)" strokeWidth="1.5">
          <path d="M 118 86 L 160 86 L 160 44 L 194 44" />
          <path d="M 118 86 L 160 86 L 160 128 L 194 128" />
          <path d="M 332 44 L 368 44" />
          <path d="M 442 44 L 478 44 L 478 72" />
          <path d="M 332 128 L 478 128 L 478 100" />
          <path d="M 492 86 L 534 86" />
          <path d="M 656 86 L 690 86" />
        </g>

        {/* Animated pulse rails */}
        <g fill="none" stroke="var(--color-accent)" strokeWidth="1.8" opacity="0.7">
          <path className="svg-flow" d="M 118 86 L 160 86 L 160 44 L 194 44 M 332 44 L 368 44 M 442 44 L 478 44 L 478 72" />
          <path className="svg-flow" d="M 118 86 L 160 86 L 160 128 L 194 128 M 332 128 L 478 128 L 478 100" />
          <path className="svg-flow" d="M 492 86 L 534 86 M 656 86 L 690 86" />
        </g>

        {/* Input node */}
        <rect x="16" y="60" width="102" height="52" rx="6" fill="var(--color-well)" stroke="var(--color-rule-2)" strokeWidth="1.1" />
        <text x="67" y="83" textAnchor="middle" fill="var(--color-ink)" fontFamily="var(--font-display)" fontSize="14" fontWeight="600">Input x</text>
        <text x="67" y="101" textAnchor="middle" fill="var(--color-muted)" fontFamily="var(--font-metric)" fontSize="11.5">dim 768</text>

        {/* Gate projection */}
        <rect x="194" y="18" width="138" height="52" rx="6" fill="var(--color-well)" stroke="var(--color-rule-2)" strokeWidth="1.1" />
        <text x="263" y="41" textAnchor="middle" fill="var(--color-ink)" fontFamily="var(--font-display)" fontSize="14" fontWeight="600">W_gate</text>
        <text x="263" y="59" textAnchor="middle" fill="var(--color-muted)" fontFamily="var(--font-metric)" fontSize="11.5">768 -&gt; 3,072</text>

        {/* SiLU activation */}
        <rect x="368" y="22" width="74" height="44" rx="6" fill="var(--color-selected-bg)" stroke="var(--color-selected-border)" strokeWidth="1.3" />
        <text x="405" y="49" textAnchor="middle" fill="var(--color-selected-fg)" fontFamily="var(--font-body)" fontSize="13.5" fontWeight="600">SiLU</text>

        {/* Up projection */}
        <rect x="194" y="102" width="138" height="52" rx="6" fill="var(--color-well)" stroke="var(--color-rule-2)" strokeWidth="1.1" />
        <text x="263" y="125" textAnchor="middle" fill="var(--color-ink)" fontFamily="var(--font-display)" fontSize="14" fontWeight="600">W_up</text>
        <text x="263" y="143" textAnchor="middle" fill="var(--color-muted)" fontFamily="var(--font-metric)" fontSize="11.5">768 -&gt; 3,072</text>

        {/* Hadamard multiply */}
        <circle cx="478" cy="86" r="14" fill="var(--color-well)" stroke="var(--color-accent)" strokeWidth="1.8" />
        <text x="478" y="91" textAnchor="middle" fill="var(--color-accent)" fontFamily="var(--font-body)" fontSize="16" fontWeight="700">×</text>

        {/* Down projection */}
        <rect x="534" y="60" width="122" height="52" rx="6" fill="var(--color-well)" stroke="var(--color-rule-2)" strokeWidth="1.1" />
        <text x="595" y="83" textAnchor="middle" fill="var(--color-ink)" fontFamily="var(--font-display)" fontSize="14" fontWeight="600">W_down</text>
        <text x="595" y="101" textAnchor="middle" fill="var(--color-muted)" fontFamily="var(--font-metric)" fontSize="11.5">3,072 -&gt; 768</text>

        {/* Output label */}
        <text x="712" y="90" textAnchor="middle" fill="var(--color-ink)" fontFamily="var(--font-metric)" fontSize="12.5" fontWeight="600">out</text>
      </svg>
      <figcaption className="specimen-caption">
        Three matrices per layer (W_gate, W_up, W_down) across 12 layers = 84,934,656 parameters (67.49% of the entire 125.8M model).
      </figcaption>
    </figure>
  );
}
