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

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  model?: ModelKey;
  context?: string;
  total_ms?: number;
  tok_per_sec?: number;
  completion_tokens?: number;
}

function checkNumericGrounding(answer: string, context: string): { matched: number; total: number } {
  if (!context.trim()) return { matched: 0, total: 0 };
  const nums = answer.match(/\b\d+(?:\.\d+)?%?/g) ?? [];
  if (nums.length === 0) return { matched: 0, total: 0 };
  const ctxNorm = context.toLowerCase();
  const matched = nums.filter((n) => ctxNorm.includes(n.toLowerCase())).length;
  return { matched, total: nums.length };
}

export function PlaygroundView({ data }: { data: SlmData }) {
  const examples = data.recorded_examples;
  const [tab, setTab] = useState<"chat" | "compare">("chat");
  const [apiUrl, setApiUrl] = useState(DEFAULT_API);

  /* Chat state */
  const [chatModel, setChatModel] = useState<ModelKey>("sft");
  const [chatInput, setChatInput] = useState("");
  const [chatContext, setChatContext] = useState("");
  const [chatTemp, setChatTemp] = useState(0.2);
  const [chatMaxTok, setChatMaxTok] = useState(96);
  const [chatBusy, setChatBusy] = useState(false);
  const [chatError, setChatError] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  /* Compare state */
  const [presetIdx, setPresetIdx] = useState(0);
  const [modelA, setModelA] = useState<ModelKey>("sft");
  const [modelB, setModelB] = useState<ModelKey>("raft");
  const [context, setContext] = useState(examples[0]?.context ?? "");
  const [question, setQuestion] = useState(examples[0]?.prompt ?? "");
  const [temp, setTemp] = useState(0.0);
  const [maxTok, setMaxTok] = useState(96);
  const [loading, setLoading] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const [resA, setResA] = useState<GenResult | null>(null);
  const [resB, setResB] = useState<GenResult | null>(null);

  const callLive = async (key: ModelKey, promptTxt: string, ctxTxt: string, t: number, mt: number): Promise<GenResult> => {
    const clean = apiUrl.replace(/\/$/, "");
    const resp = await fetch(`${clean}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: key,
        prompt: promptTxt,
        context: ctxTxt,
        temperature: t,
        top_p: 0.95,
        max_new_tokens: mt,
      }),
    });
    if (!resp.ok) {
      throw new Error(`Server returned HTTP ${resp.status}`);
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

  const sendChat = async (overridePrompt?: string, overrideContext?: string) => {
    const q = (overridePrompt ?? chatInput).trim();
    const c = overrideContext !== undefined ? overrideContext : chatContext;
    if (!q || chatBusy) return;
    setChatError("");
    setChatBusy(true);
    setChatInput("");
    const userMsg: ChatMessage = { id: `u-${Date.now()}`, role: "user", text: q, context: c.trim() || undefined };
    setMessages((prev) => [...prev, userMsg]);
    try {
      const res = await callLive(chatModel, q, c, chatTemp, chatMaxTok);
      const botMsg: ChatMessage = {
        id: `a-${Date.now()}`,
        role: "assistant",
        text: res.text || "(empty completion)",
        model: chatModel,
        context: c.trim() || undefined,
        total_ms: res.total_ms,
        tok_per_sec: res.tok_per_sec,
        completion_tokens: res.completion_tokens,
      };
      setMessages((prev) => [...prev, botMsg]);
    } catch (err) {
      setChatError(err instanceof Error ? `${err.message}. Wait a few seconds and retry.` : "Generation failed.");
    } finally {
      setChatBusy(false);
    }
  };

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
    const txt = examples[presetIdx]?.outputs[key];
    return txt ? { text: txt, source: "recorded" } : null;
  };

  const runCompare = async () => {
    setLoading(true);
    setStatusMsg("Running live comparison (cold start takes a few seconds)...");
    try {
      const a = await callLive(modelA, question, context, temp, maxTok);
      setResA(a);
      const b = await callLive(modelB, question, context, temp, maxTok);
      setResB(b);
      setStatusMsg("Live responses received.");
    } catch (err) {
      setStatusMsg(err instanceof Error ? `${err.message}. Retry in a few seconds.` : "Request failed.");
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
            {res?.source === "live" ? "Live" : "Held-out eval"}
          </span>
        </div>
        <p className="output-text">{res ? res.text : "Select a preset or run live generation."}</p>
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
            <h1>Chat with all nine checkpoints</h1>
            <p>
              Converse freely with any model from raw pretraining through SFT, RL, and RAFT, or switch to Compare for side-by-side testing.
            </p>
          </div>

          <div className="pill-row" role="group" aria-label="Playground mode">
            <button type="button" className="tab-pill" aria-pressed={tab === "chat"} onClick={() => setTab("chat")}>
              Chat
            </button>
            <button type="button" className="tab-pill" aria-pressed={tab === "compare"} onClick={() => setTab("compare")}>
              Compare two models
            </button>
          </div>

          {tab === "chat" ? (
            <div className="specimen chat-shell">
              <div className="chat-toolbar">
                <div className="field" style={{ flex: "1 1 260px" }}>
                  <label htmlFor="chat-model">Active checkpoint</label>
                  <select id="chat-model" value={chatModel} onChange={(e) => setChatModel(e.target.value as ModelKey)}>
                    {ALL_MODELS.map((k) => (
                      <option key={k} value={k}>{MODEL_META[k].label}</option>
                    ))}
                  </select>
                </div>
                <div className="field" style={{ width: "160px" }}>
                  <label htmlFor="chat-temp">Temp: {chatTemp.toFixed(1)}</label>
                  <input id="chat-temp" type="range" min={0} max={1.2} step={0.1} value={chatTemp} onChange={(e) => setChatTemp(Number(e.target.value))} />
                </div>
                <div className="field" style={{ width: "160px" }}>
                  <label htmlFor="chat-max">Max tok: {chatMaxTok}</label>
                  <input id="chat-max" type="range" min={32} max={256} step={16} value={chatMaxTok} onChange={(e) => setChatMaxTok(Number(e.target.value))} />
                </div>
                {messages.length > 0 && (
                  <button type="button" className="btn btn--sm" onClick={() => { setMessages([]); setChatError(""); }}>
                    Clear chat
                  </button>
                )}
              </div>

              <div className="chat-log" role="log" aria-live="polite">
                {messages.length === 0 ? (
                  <div className="chat-empty">
                    <p style={{ color: "var(--color-ink)", fontWeight: 500 }}>Start a conversation with {MODEL_META[chatModel].label}.</p>
                    <p className="specimen-caption" style={{ marginTop: 0 }}>
                      Tip: Attach a biomedical passage below for grounded QA and refusal testing, or leave it blank for free prompting.
                    </p>
                    <div className="pill-row" style={{ marginTop: "var(--space-sm)", marginBottom: 0 }}>
                      <button
                        type="button"
                        className="tab-pill"
                        onClick={() => {
                          setChatModel("base");
                          void sendChat("In a randomized controlled trial evaluating metformin versus placebo in patients with type 2 diabetes,", "");
                        }}
                      >
                        Test base completer
                      </button>
                      <button
                        type="button"
                        className="tab-pill"
                        onClick={() => {
                          const ex = examples[0];
                          if (!ex) return;
                          setChatContext(ex.context);
                          setChatModel("sft");
                          void sendChat(ex.prompt, ex.context);
                        }}
                      >
                        Grounded QA sample
                      </button>
                      <button
                        type="button"
                        className="tab-pill"
                        onClick={() => {
                          const ex = examples[1];
                          if (!ex) return;
                          setChatContext(ex.context);
                          setChatModel("raft");
                          void sendChat(ex.prompt, ex.context);
                        }}
                      >
                        Refusal test
                      </button>
                    </div>
                  </div>
                ) : (
                  messages.map((m) => {
                    const g = m.role === "assistant" && m.context ? checkNumericGrounding(m.text, m.context) : null;
                    return (
                      <div key={m.id} className={m.role === "user" ? "chat-msg chat-msg--user" : "chat-msg chat-msg--bot"}>
                        <div className="chat-meta">
                          <span>{m.role === "user" ? "You" : MODEL_META[m.model ?? chatModel].label}</span>
                          {m.total_ms !== undefined && <span className="num">{(m.total_ms / 1000).toFixed(2)} s</span>}
                          {m.tok_per_sec !== undefined && <span className="num">{m.tok_per_sec} tok/s</span>}
                          {g && g.total > 0 && <span className="num">nums {g.matched}/{g.total}</span>}
                        </div>
                        <p className="chat-body">{m.text}</p>
                      </div>
                    );
                  })
                )}
                {chatBusy && (
                  <div className="chat-msg chat-msg--bot">
                    <div className="chat-meta"><span>{MODEL_META[chatModel].label}</span></div>
                    <p className="chat-body" style={{ color: "var(--color-muted)" }}>Generating response (first wake takes ~5 s)...</p>
                  </div>
                )}
              </div>

              <details className="chat-details">
                <summary>Attach context passage (optional, for grounded QA and RAFT)</summary>
                <div className="field" style={{ marginTop: "var(--space-sm)" }}>
                  <label htmlFor="chat-ctx">Biomedical context</label>
                  <textarea id="chat-ctx" placeholder="Paste a PubMed paragraph or multiple numbered passages..." value={chatContext} onChange={(e) => setChatContext(e.target.value)} />
                </div>
              </details>

              <form
                className="chat-compose"
                onSubmit={(e) => {
                  e.preventDefault();
                  void sendChat();
                }}
              >
                <label htmlFor="chat-input" className="sr-only">Message</label>
                <input
                  id="chat-input"
                  type="text"
                  placeholder={chatModel === "base" ? "Enter a sentence to continue..." : "Ask a biomedical question..."}
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                />
                <button type="submit" className="btn btn--primary" disabled={chatBusy || !chatInput.trim()}>
                  {chatBusy ? "Sending..." : "Send"}
                </button>
              </form>
              {chatError && <p className="specimen-caption" style={{ color: "var(--color-clay)" }}>{chatError}</p>}
            </div>
          ) : (
            <>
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
                    <label htmlFor="model-b">Checkpoint B</label>
                    <select id="model-b" value={modelB} onChange={(e) => { setModelB(e.target.value as ModelKey); setResB(null); }}>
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

                <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: "var(--space-sm)", marginTop: "var(--space-md)", borderTop: "var(--rule-hair) solid var(--color-rule)", paddingTop: "var(--space-md)" }}>
                  <span className="specimen-caption" style={{ marginTop: 0 }}>
                    {statusMsg || "Showing held-out evaluation outputs by default. Click Compare live to re-run with your edits."}
                  </span>
                  <button type="button" className="btn btn--primary" onClick={() => void runCompare()} disabled={loading}>
                    {loading ? "Generating..." : "Compare live"}
                  </button>
                </div>
              </div>

              <div className="output-grid output-grid--compare">
                {renderPanel(modelA, getShown(modelA, resA))}
                {renderPanel(modelB, getShown(modelB, resB))}
              </div>
            </>
          )}

          <details className="chat-details" style={{ marginTop: "var(--space-lg)" }}>
            <summary>Advanced endpoint override</summary>
            <div className="field" style={{ marginTop: "var(--space-sm)", maxWidth: "560px" }}>
              <label htmlFor="api-override">Inference API base URL</label>
              <input id="api-override" type="url" value={apiUrl} onChange={(e) => setApiUrl(e.target.value)} />
            </div>
          </details>
        </div>
      </section>
    </div>
  );
}
