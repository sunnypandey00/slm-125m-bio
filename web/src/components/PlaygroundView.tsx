import { useState } from "react";
import { ALL_MODELS, MODAL_API_URL, MODEL_META, type ModelKey, type SlmData } from "../types";

const DEFAULT_API = (import.meta.env.VITE_API_URL as string | undefined) || MODAL_API_URL;

interface GenResult {
  text: string;
  prompt_tokens?: number;
  completion_tokens?: number;
  total_ms?: number;
  tok_per_sec?: number;
  source: "live" | "recorded";
}

function checkNumericGrounding(answer: string, context: string): { matched: number; total: number } {
  const nums = answer.match(/\b\d+(?:\.\d+)?%?/g) ?? [];
  if (nums.length === 0) return { matched: 0, total: 0 };
  const ctxNorm = context.toLowerCase();
  const matched = nums.filter((n) => ctxNorm.includes(n.toLowerCase())).length;
  return { matched, total: nums.length };
}

export function PlaygroundView({ data }: { data: SlmData }) {
  const examples = data.recorded_examples;
  const [presetIdx, setPresetIdx] = useState(0);
  const [modelA, setModelA] = useState<ModelKey>("sft");
  const [modelB, setModelB] = useState<ModelKey>("raft");
  const [compare, setCompare] = useState(true);
  const [context, setContext] = useState(examples[0]?.context ?? "");
  const [question, setQuestion] = useState(examples[0]?.prompt ?? "");
  const [temp, setTemp] = useState(0.0);
  const [maxTok, setMaxTok] = useState(96);
  const [apiUrl, setApiUrl] = useState(DEFAULT_API);
  const [loading, setLoading] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const [resA, setResA] = useState<GenResult | null>(null);
  const [resB, setResB] = useState<GenResult | null>(null);

  const loadPreset = (idx: number) => {
    const ex = examples[idx];
    if (!ex) return;
    setPresetIdx(idx);
    setContext(ex.context);
    setQuestion(ex.prompt);
    setResA(null);
    setResB(null);
    setStatusMsg("");
  };

  const getShown = (key: ModelKey, live: GenResult | null): GenResult | null => {
    if (live) return live;
    const ex = examples[presetIdx];
    const txt = ex?.outputs[key];
    if (!txt) return null;
    return { text: txt, source: "recorded" };
  };

  const callLive = async (key: ModelKey): Promise<GenResult> => {
    const clean = apiUrl.replace(/\/$/, "");
    const resp = await fetch(`${clean}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: key,
        prompt: question,
        context,
        temperature: temp,
        top_p: 0.95,
        max_new_tokens: maxTok,
      }),
    });
    if (!resp.ok) {
      throw new Error(`Endpoint returned HTTP ${resp.status}`);
    }
    const json = await resp.json();
    return {
      text: json.text,
      prompt_tokens: json.prompt_tokens,
      completion_tokens: json.completion_tokens,
      total_ms: json.total_ms,
      tok_per_sec: json.tok_per_sec,
      source: "live",
    };
  };

  const handleRun = async () => {
    if (!apiUrl.trim()) {
      setStatusMsg("No live API endpoint configured yet. Showing real recorded D_eval outputs below; paste your FastAPI URL to run live inference.");
      return;
    }
    setLoading(true);
    setStatusMsg("Sending request to inference endpoint (cold start can take 15 to 30 s)...");
    try {
      const a = await callLive(modelA);
      setResA(a);
      if (compare) {
        const b = await callLive(modelB);
        setResB(b);
      }
      setStatusMsg("Live response received.");
    } catch (err) {
      setStatusMsg(err instanceof Error ? `${err.message}. Check CORS or wake the backend server.` : "Request failed.");
    } finally {
      setLoading(false);
    }
  };

  const renderPanel = (key: ModelKey, res: GenResult | null) => {
    const ground = res ? checkNumericGrounding(res.text, context) : { matched: 0, total: 0 };
    return (
      <div className="output-well" key={key}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "var(--space-sm)" }}>
          <span className="model-name">{MODEL_META[key].label}</span>
          <span className={res?.source === "live" ? "status-chip" : "status-chip status-chip--warn"}>
            {res?.source === "live" ? "Live API" : "Recorded D_eval"}
          </span>
        </div>
        <p className="output-text">{res ? res.text : "Select a preset or connect an endpoint to generate."}</p>
        <div className="telemetry-row">
          <span>
            Numbers grounded:{" "}
            <strong style={{ color: "var(--color-ink)" }}>
              {ground.total > 0 ? `${ground.matched}/${ground.total}` : "none in output"}
            </strong>
          </span>
          {res?.tok_per_sec !== undefined && <span>{res.tok_per_sec} tok/s</span>}
          {res?.total_ms !== undefined && <span>{(res.total_ms / 1000).toFixed(2)} s</span>}
          {res?.completion_tokens !== undefined && <span>{res.completion_tokens} tok</span>}
        </div>
      </div>
    );
  };

  return (
    <div className="animate-view">
      <section className="section section--open" style={{ paddingTop: "var(--space-2xl)" }}>
        <div className="shell">
          <div className="section-head">
            <h1>Compare all six checkpoints side by side</h1>
            <p>
              Inspect real held-out D_eval completions instantaneously, or connect your FastAPI inference endpoint for live generation.
            </p>
          </div>

          <div className="pill-row" role="group" aria-label="Curated biomedical evaluation presets">
            {examples.map((ex, i) => (
              <button
                key={ex.id}
                type="button"
                className="tab-pill"
                aria-pressed={presetIdx === i}
                onClick={() => loadPreset(i)}
              >
                {ex.mode}: {ex.answerable ? "Answerable" : "Refusal test"}
              </button>
            ))}
          </div>

          <div className="specimen" style={{ marginBottom: "var(--space-xl)" }}>
            <div className="controls-grid">
              <div className="field">
                <label htmlFor="model-a">Checkpoint A</label>
                <select id="model-a" value={modelA} onChange={(e) => { setModelA(e.target.value as ModelKey); setResA(null); }}>
                  {ALL_MODELS.map((k) => (
                    <option key={k} value={k}>{MODEL_META[k].label}</option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="model-b">Checkpoint B (compare mode)</label>
                <select
                  id="model-b"
                  value={modelB}
                  disabled={!compare}
                  onChange={(e) => { setModelB(e.target.value as ModelKey); setResB(null); }}
                >
                  {ALL_MODELS.map((k) => (
                    <option key={k} value={k}>{MODEL_META[k].label}</option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="ctx-input">Biomedical context passage</label>
                <textarea id="ctx-input" value={context} onChange={(e) => setContext(e.target.value)} />
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-md)" }}>
                <div className="field">
                  <label htmlFor="q-input">Question</label>
                  <input id="q-input" type="text" value={question} onChange={(e) => setQuestion(e.target.value)} />
                </div>
                <div className="controls-grid">
                  <div className="field">
                    <label htmlFor="temp-input">Temperature: {temp.toFixed(1)}</label>
                    <input id="temp-input" type="range" min={0} max={1.2} step={0.1} value={temp} onChange={(e) => setTemp(Number(e.target.value))} />
                  </div>
                  <div className="field">
                    <label htmlFor="tok-input">Max new tokens: {maxTok}</label>
                    <input id="tok-input" type="range" min={32} max={256} step={16} value={maxTok} onChange={(e) => setMaxTok(Number(e.target.value))} />
                  </div>
                </div>
              </div>
            </div>

            <div style={{ display: "flex", flexWrap: "wrap", gap: "var(--space-sm)", alignItems: "flex-end", marginTop: "var(--space-md)", borderTop: "var(--rule-hair) solid var(--color-rule)", paddingTop: "var(--space-md)" }}>
              <div className="field" style={{ flex: "1 1 280px" }}>
                <label htmlFor="api-input">Live FastAPI endpoint URL (optional)</label>
                <input
                  id="api-input"
                  type="url"
                  placeholder="https://your-inference-endpoint.example.com"
                  value={apiUrl}
                  onChange={(e) => setApiUrl(e.target.value)}
                />
              </div>
              <button type="button" className="btn btn--sm" onClick={() => setCompare((c) => !c)}>
                {compare ? "Single view" : "Compare two"}
              </button>
              <button type="button" className="btn btn--primary" onClick={handleRun} disabled={loading}>
                {loading ? "Generating..." : "Run live inference"}
              </button>
            </div>
            <p className="specimen-caption" style={{ minHeight: "1.4em" }}>{statusMsg || "Connected to the scale-to-zero Modal inference API (all 9 checkpoints). Switch presets for instant recorded comparisons or click Run live inference."}</p>
          </div>

          <div className={compare ? "output-grid output-grid--compare" : "output-grid"}>
            {renderPanel(modelA, getShown(modelA, resA))}
            {compare && renderPanel(modelB, getShown(modelB, resB))}
          </div>
        </div>
      </section>
    </div>
  );
}
