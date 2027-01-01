import { useState } from "react";
import { MODAL_API_URL, MODEL_META, MODELS_ORDER, type ModelKey, type SlmData } from "../types";

const DEFAULT_API = (import.meta.env.VITE_API_URL as string | undefined) || MODAL_API_URL;

const TB_CONTEXT =
  "Tuberculosis (TB) is a contagious bacterial infection caused by Mycobacterium tuberculosis that primarily affects the lungs. Standard diagnosis relies on the tuberculin skin test (TST), interferon-gamma release assays (IGRAs), chest X-rays, and GeneXpert MTB/RIF sputum testing. Active drug-susceptible TB is treated with a 6-month regimen of four first-line antibiotics: isoniazid, rifampin, ethambutol, and pyrazinamide.";

const MULTI_CONTEXT =
  "Alpha-1 adrenergic blockers lower peripheral vascular resistance by relaxing vascular smooth muscle.\n\nIn a randomized trial of 420 adults with type 2 diabetes, daily 500 mg metformin reduced mean HbA1c by 1.2% over 24 weeks (p < 0.001).\n\nLoop diuretics inhibit the Na-K-2Cl cotransporter in the thick ascending limb of the loop of Henle.";

const MODE_LABELS: Record<string, string> = {
  raw: "Raw continuation",
  raw_grounded: "Raw + context",
  closed_book: "Closed-book chat tokens",
  grounded: "Grounded <context> tokens",
  raft_multi_passage: "RAFT <passage id=i> tokens",
};

interface GenResult {
  text: string;
  prompt_mode?: string;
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
  prompt_mode?: string;
  total_ms?: number;
  tok_per_sec?: number;
  completion_tokens?: number;
}

interface AllRunItem {
  key: ModelKey;
  status: "pending" | "running" | "done" | "error";
  text?: string;
  prompt_mode?: string;
  total_ms?: number;
  tok_per_sec?: number;
  completion_tokens?: number;
  error?: string;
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
  const [tab, setTab] = useState<"chat" | "all" | "compare">("chat");
  const apiUrl = DEFAULT_API;

  /* Shared generation controls */
  const [chatInput, setChatInput] = useState("");
  const [chatContext, setChatContext] = useState("");
  const [chatTemp, setChatTemp] = useState(0.0);
  const [chatMaxTok, setChatMaxTok] = useState(96);
  const [chatError, setChatError] = useState("");

  /* Single chat state */
  const [chatModel, setChatModel] = useState<ModelKey>("raft");
  const [chatBusy, setChatBusy] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  /* Run-all sweep state */
  const [allBusy, setAllBusy] = useState(false);
  const [allResults, setAllResults] = useState<AllRunItem[]>([]);
  const [allPromptShown, setAllPromptShown] = useState("");
  const [allCtxShown, setAllCtxShown] = useState("");

  /* Compare two state */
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
      prompt_mode: json.prompt_mode,
      prompt_tokens: json.prompt_tokens,
      completion_tokens: json.completion_tokens,
      total_ms: json.total_ms,
      tok_per_sec: json.tok_per_sec,
      source: "live",
    };
  };

  const sendChat = async () => {
    const q = chatInput.trim();
    if (!q || chatBusy) return;
    setChatError("");
    setChatBusy(true);
    setChatInput("");
    const userMsg: ChatMessage = { id: `u-${Date.now()}`, role: "user", text: q, context: chatContext.trim() || undefined };
    setMessages((prev) => [...prev, userMsg]);
    try {
      const res = await callLive(chatModel, q, chatContext, chatTemp, chatMaxTok);
      const botMsg: ChatMessage = {
        id: `a-${Date.now()}`,
        role: "assistant",
        text: res.text || "(empty completion)",
        model: chatModel,
        context: chatContext.trim() || undefined,
        prompt_mode: res.prompt_mode,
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

  const runAllSix = async () => {
    const q = chatInput.trim();
    if (!q || allBusy) return;
    setChatError("");
    setAllBusy(true);
    setAllPromptShown(q);
    setAllCtxShown(chatContext);
    setAllResults(MODELS_ORDER.map((key) => ({ key, status: "pending" })));

    for (const key of MODELS_ORDER) {
      setAllResults((prev) => prev.map((it) => (it.key === key ? { ...it, status: "running" } : it)));
      try {
        const res = await callLive(key, q, chatContext, chatTemp, chatMaxTok);
        setAllResults((prev) =>
          prev.map((it) =>
            it.key === key
              ? {
                  ...it,
                  status: "done",
                  text: res.text || "(empty completion)",
                  prompt_mode: res.prompt_mode,
                  total_ms: res.total_ms,
                  tok_per_sec: res.tok_per_sec,
                  completion_tokens: res.completion_tokens,
                }
              : it
          )
        );
      } catch (err) {
        setAllResults((prev) =>
          prev.map((it) =>
            it.key === key
              ? { ...it, status: "error", error: err instanceof Error ? err.message : "Failed" }
              : it
          )
        );
      }
    }
    setAllBusy(false);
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
    setStatusMsg("Running live comparison...");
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

  const renderSampleChips = () => (
    <div style={{ display: "flex", flexWrap: "wrap", gap: "var(--space-xs)" }}>
      <button
        type="button"
        className="tab-pill"
        onClick={() => {
          setChatContext(TB_CONTEXT);
          setChatInput("How long is standard first-line antibiotic treatment for active TB, and which four drugs are used?");
        }}
      >
        TB single-doc
      </button>
      <button
        type="button"
        className="tab-pill"
        onClick={() => {
          setChatContext(MULTI_CONTEXT);
          setChatInput("By how much did daily 500 mg metformin reduce HbA1c over 24 weeks?");
        }}
      >
        Multi-passage RAFT
      </button>
      <button
        type="button"
        className="tab-pill"
        onClick={() => {
          const ex = examples[1];
          if (!ex) return;
          setChatContext(ex.context);
          setChatInput(ex.prompt);
        }}
      >
        Refusal test
      </button>
      <button
        type="button"
        className="tab-pill"
        onClick={() => {
          setChatContext("");
          setChatInput("What is the mechanism of action of beta-blockers?");
        }}
      >
        Closed-book QA
      </button>
    </div>
  );

  const renderPanel = (key: ModelKey, res: GenResult | null) => {
    const ground = res ? checkNumericGrounding(res.text, context) : { matched: 0, total: 0 };
    return (
      <div className="output-well" key={key}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "var(--space-sm)" }}>
          <span className="model-name">{MODEL_META[key].label}</span>
          <span className={res?.source === "live" ? "status-chip" : "status-chip status-chip--warn"}>
            {res?.source === "live" ? (res.prompt_mode ? MODE_LABELS[res.prompt_mode] ?? "Live" : "Live") : "Recorded"}
          </span>
        </div>
        <p className="output-text">{res ? res.text : "Select a preset or run live generation."}</p>
        <div className="telemetry-row">
          <span>
            Grounded:{" "}
            <strong style={{ color: "var(--color-ink)" }}>
              {ground.total > 0 ? `${ground.matched}/${ground.total}` : "no numbers"}
            </strong>
          </span>
          {res?.tok_per_sec !== undefined && <span>{res.tok_per_sec} tok/s</span>}
          {res?.total_ms !== undefined && <span>{(res.total_ms / 1000).toFixed(2)} s</span>}
          {res?.completion_tokens !== undefined && <span>{res.completion_tokens} tok</span>}
        </div>
      </div>
    );
  };

  const doneCount = allResults.filter((r) => r.status === "done" || r.status === "error").length;

  return (
    <div className="animate-view">
      <section className="section section--open" style={{ paddingTop: "var(--space-2xl)" }}>
        <div className="shell">
          <div className="section-head">
            <h1>Test all six biomedical models</h1>
            <p>
              Applies exact training special tokens automatically for closed-book, single-doc, and multi-passage RAFT.
            </p>
          </div>

          <div className="pill-row" role="group" aria-label="Playground mode">
            <button type="button" className="tab-pill" aria-pressed={tab === "chat"} onClick={() => setTab("chat")}>
              Single chat
            </button>
            <button type="button" className="tab-pill" aria-pressed={tab === "all"} onClick={() => setTab("all")}>
              Run all 6 models
            </button>
            <button type="button" className="tab-pill" aria-pressed={tab === "compare"} onClick={() => setTab("compare")}>
              Compare two
            </button>
          </div>

          {tab === "chat" && (
            <div className="specimen chat-shell">
              <div className="chat-toolbar">
                <div className="field" style={{ flex: "1 1 260px" }}>
                  <label htmlFor="chat-model">Selected model</label>
                  <select id="chat-model" value={chatModel} onChange={(e) => setChatModel(e.target.value as ModelKey)}>
                    {MODELS_ORDER.map((k) => (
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

              <div className="field">
                <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: "var(--space-xs)" }}>
                  <label htmlFor="chat-ctx">Context passage (blank = closed-book; separate passages with blank lines for RAFT)</label>
                  {renderSampleChips()}
                </div>
                <textarea
                  id="chat-ctx"
                  placeholder="Paste one or more biomedical passages. Leave blank for closed-book QA."
                  value={chatContext}
                  onChange={(e) => setChatContext(e.target.value)}
                />
              </div>

              {messages.length > 0 && (
                <div className="chat-log" role="log" aria-live="polite">
                  {messages.map((m) => {
                    const g = m.role === "assistant" && m.context ? checkNumericGrounding(m.text, m.context) : null;
                    return (
                      <div key={m.id} className={m.role === "user" ? "chat-msg chat-msg--user" : "chat-msg chat-msg--bot"}>
                        <div className="chat-meta">
                          <span>{m.role === "user" ? "You" : MODEL_META[m.model ?? chatModel].label}</span>
                          {m.prompt_mode && <span>{MODE_LABELS[m.prompt_mode] ?? m.prompt_mode}</span>}
                          {m.total_ms !== undefined && <span className="num">{(m.total_ms / 1000).toFixed(2)} s</span>}
                          {m.tok_per_sec !== undefined && <span className="num">{m.tok_per_sec} tok/s</span>}
                          {g && g.total > 0 && <span className="num">Grounded {g.matched}/{g.total}</span>}
                        </div>
                        <p className="chat-body">{m.text}</p>
                      </div>
                    );
                  })}
                  {chatBusy && (
                    <div className="chat-msg chat-msg--bot">
                      <div className="chat-meta"><span>{MODEL_META[chatModel].label}</span></div>
                      <p className="chat-body gen-status">
                        <svg className="gen-wave" viewBox="0 0 24 16" width="20" height="14" aria-hidden="true">
                          <rect className="gen-wave-bar" x="2" y="3" width="4" height="10" rx="2" fill="var(--color-accent)" />
                          <rect className="gen-wave-bar" x="10" y="3" width="4" height="10" rx="2" fill="var(--color-accent)" style={{ animationDelay: "140ms" }} />
                          <rect className="gen-wave-bar" x="18" y="3" width="4" height="10" rx="2" fill="var(--color-accent)" style={{ animationDelay: "280ms" }} />
                        </svg>
                        Generating response...
                      </p>
                    </div>
                  )}
                </div>
              )}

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
              {chatError && <p className="specimen-caption" style={{ color: "var(--color-clay)", marginTop: 0 }}>{chatError}</p>}
            </div>
          )}

          {tab === "all" && (
            <div className="specimen chat-shell">
              <div className="chat-toolbar">
                <div className="field" style={{ width: "180px" }}>
                  <label htmlFor="all-temp">Temp: {chatTemp.toFixed(1)}</label>
                  <input id="all-temp" type="range" min={0} max={1.2} step={0.1} value={chatTemp} onChange={(e) => setChatTemp(Number(e.target.value))} />
                </div>
                <div className="field" style={{ width: "180px" }}>
                  <label htmlFor="all-max">Max tok: {chatMaxTok}</label>
                  <input id="all-max" type="range" min={32} max={256} step={16} value={chatMaxTok} onChange={(e) => setChatMaxTok(Number(e.target.value))} />
                </div>
                {allResults.length > 0 && (
                  <button type="button" className="btn btn--sm" onClick={() => { setAllResults([]); setChatError(""); }}>
                    Clear results
                  </button>
                )}
              </div>

              <div className="field">
                <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: "var(--space-xs)" }}>
                  <label htmlFor="all-ctx">Biomedical context passage</label>
                  {renderSampleChips()}
                </div>
                <textarea
                  id="all-ctx"
                  placeholder="Paste context or leave blank for closed-book across all six models."
                  value={chatContext}
                  onChange={(e) => setChatContext(e.target.value)}
                />
              </div>

              <form
                className="chat-compose"
                onSubmit={(e) => {
                  e.preventDefault();
                  void runAllSix();
                }}
              >
                <label htmlFor="all-input" className="sr-only">Question</label>
                <input
                  id="all-input"
                  type="text"
                  placeholder="Ask one question to sweep all 6 models..."
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                />
                <button type="submit" className="btn btn--primary" disabled={allBusy || !chatInput.trim()}>
                  {allBusy ? `Running ${doneCount}/6...` : "Run all 6 models"}
                </button>
              </form>
              {chatError && <p className="specimen-caption" style={{ color: "var(--color-clay)", marginTop: 0 }}>{chatError}</p>}

              {allResults.length > 0 && (
                <div className="all-grid-wrap">
                  <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "baseline", gap: "var(--space-sm)" }}>
                    <h3 style={{ fontSize: "1.25rem" }}>{allPromptShown}</h3>
                    <span className="num" style={{ fontSize: "var(--text-sm)", color: "var(--color-muted)" }}>
                      {doneCount} / {MODELS_ORDER.length} complete
                    </span>
                  </div>
                  <div className="all-grid">
                    {allResults.map((item) => {
                      const g = item.text ? checkNumericGrounding(item.text, allCtxShown) : null;
                      return (
                        <div className="output-well" style={{ background: "var(--color-inset)", padding: "var(--space-md)" }} key={item.key}>
                          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "var(--space-xs)" }}>
                            <span className="model-name" style={{ fontSize: "var(--text-sm)" }}>{MODEL_META[item.key].label}</span>
                            <span className={item.status === "done" ? "status-chip" : "status-chip status-chip--warn"} style={{ fontSize: "0.78rem" }}>
                              {item.status === "done" ? "Done" : item.status === "running" ? "Running" : item.status === "error" ? "Error" : "Queued"}
                            </span>
                          </div>
                          <p className="chat-body" style={{ fontSize: "var(--text-sm)", color: item.status === "done" ? "var(--color-ink)" : "var(--color-muted)" }}>
                            {item.status === "done" ? item.text : item.status === "error" ? item.error : item.status === "running" ? "Loading and generating..." : "Waiting in queue..."}
                          </p>
                          {item.status === "done" && (
                            <div className="telemetry-row" style={{ fontSize: "0.8rem" }}>
                              {item.prompt_mode && <span>{MODE_LABELS[item.prompt_mode] ?? item.prompt_mode}</span>}
                              {item.total_ms !== undefined && <span>{(item.total_ms / 1000).toFixed(2)} s</span>}
                              {item.tok_per_sec !== undefined && <span>{item.tok_per_sec} tok/s</span>}
                              {g && g.total > 0 && <span>Grounded {g.matched}/{g.total}</span>}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}

          {tab === "compare" && (
            <>
              <div className="pill-row" role="group" aria-label="Evaluation presets">
                {examples.map((ex, i) => (
                  <button
                    key={ex.id}
                    type="button"
                    className="tab-pill"
                    aria-pressed={presetIdx === i}
                    onClick={() => loadPreset(i)}
                  >
                    {ex.mode}
                  </button>
                ))}
              </div>

              <div className="specimen" style={{ marginBottom: "var(--space-xl)" }}>
                <div className="controls-grid">
                  <div className="field">
                    <label htmlFor="model-a">Model A</label>
                    <select id="model-a" value={modelA} onChange={(e) => { setModelA(e.target.value as ModelKey); setResA(null); }}>
                      {MODELS_ORDER.map((k) => (
                        <option key={k} value={k}>{MODEL_META[k].label}</option>
                      ))}
                    </select>
                  </div>
                  <div className="field">
                    <label htmlFor="model-b">Model B</label>
                    <select id="model-b" value={modelB} onChange={(e) => { setModelB(e.target.value as ModelKey); setResB(null); }}>
                      {MODELS_ORDER.map((k) => (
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
                        <label htmlFor="temp-input">Temp: {temp.toFixed(1)}</label>
                        <input id="temp-input" type="range" min={0} max={1.2} step={0.1} value={temp} onChange={(e) => setTemp(Number(e.target.value))} />
                      </div>
                      <div className="field">
                        <label htmlFor="tok-input">Max tok: {maxTok}</label>
                        <input id="tok-input" type="range" min={32} max={256} step={16} value={maxTok} onChange={(e) => setMaxTok(Number(e.target.value))} />
                      </div>
                    </div>
                  </div>
                </div>

                <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: "var(--space-sm)", marginTop: "var(--space-md)", borderTop: "var(--rule-hair) solid var(--color-rule)", paddingTop: "var(--space-md)" }}>
                  <span className="specimen-caption" style={{ marginTop: 0 }}>
                    {statusMsg || "Showing recorded outputs by default. Click Compare live to re-run."}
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
        </div>
      </section>
    </div>
  );
}
