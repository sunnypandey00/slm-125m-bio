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
    bio: ["Myco", "bacterium", " tuber", "culosis"],
    gpt2: ["My", "cob", "acter", "ium", " tub", "erc", "ul", "osis"],
  },
  {
    id: "pk",
    label: "pharmacokinetics",
    bio: ["pharmaco", "kinetics"],
    gpt2: ["ph", "arm", "ac", "ok", "inet", "ics"],
  },
  {
    id: "hba1c",
    label: "hypertriglyceridemia",
    bio: ["hyper", "triglycerid", "emia"],
    gpt2: ["hyper", "tr", "ig", "ly", "cer", "id", "emia"],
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
        Illustrative subword split showing why domain-trained 16K BPE achieves 4.89 vs 4.06 chars/token (+20.4% measured compression).
      </figcaption>
    </figure>
  );
}
