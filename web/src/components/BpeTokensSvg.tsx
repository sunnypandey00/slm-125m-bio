import { useState } from "react";

interface SampleTerm {
  id: string;
  label: string;
  bio: string[];
  gpt2: string[];
}

const TERMS: SampleTerm[] = [
  {
    id: "tb",
    label: "Mycobacterium tuberculosis",
    bio: ["Myc", "obacterium", " tuberculosis"],
    gpt2: ["My", "c", "ob", "acter", "ium", " tuberculosis"],
  },
  {
    id: "hcc",
    label: "hepatocellular carcinoma",
    bio: ["he", "pat", "ocellular", " carcinoma"],
    gpt2: ["he", "p", "ato", "cell", "ular", " carcin", "oma"],
  },
  {
    id: "ihc",
    label: "immunohistochemistry",
    bio: ["immun", "ohist", "ochemistry"],
    gpt2: ["im", "mun", "oh", "ist", "ochemistry"],
  },
];

export function BpeTokensSvg() {
  const [sel, setSel] = useState("tb");
  const term = TERMS.find((t) => t.id === sel) ?? TERMS[0];

  return (
    <figure className="specimen specimen--paper" style={{ marginBottom: "var(--space-lg)" }} aria-label="Interactive biomedical BPE tokenization comparison">
      <div className="pill-row" role="group" aria-label="Select biomedical term" style={{ marginBottom: "var(--space-sm)" }}>
        {TERMS.map((t) => (
          <button
            key={t.id}
            type="button"
            className="tab-pill"
            aria-pressed={sel === t.id}
            onClick={() => setSel(t.id)}
          >
            {t.label}
          </button>
        ))}
      </div>

      <div key={term.id} className="animate-view bpe-demo">
        <div className="bpe-row">
          <span className="bpe-label">Custom 16K BPE ({term.bio.length} tok)</span>
          <div className="bpe-chips">
            {term.bio.map((tok, i) => (
              <span key={i} className="bpe-chip bpe-chip--bio" style={{ animationDelay: `${i * 55}ms` }}>
                {tok}
              </span>
            ))}
          </div>
        </div>
        <div className="bpe-row">
          <span className="bpe-label">GPT-2 50K ({term.gpt2.length} tok)</span>
          <div className="bpe-chips">
            {term.gpt2.map((tok, i) => (
              <span key={i} className="bpe-chip bpe-chip--gpt" style={{ animationDelay: `${i * 45}ms` }}>
                {tok}
              </span>
            ))}
          </div>
        </div>
      </div>

      <figcaption className="specimen-caption">
        Exact measured token splits from Sunny8804/slm-125m-bio-base (16K BPE) versus GPT-2 (50K): 4.89 vs 4.06 chars/token overall (+20.4%).
      </figcaption>
    </figure>
  );
}
