import { useEffect, useState } from "react";
import { Menu, Moon, Sun, X } from "lucide-react";
import { ArchitectureView } from "./components/ArchitectureView";
import { ComputeView } from "./components/ComputeView";
import { DataView } from "./components/DataView";
import { OverviewView } from "./components/OverviewView";
import { PlaygroundView } from "./components/PlaygroundView";
import { TrainingView } from "./components/TrainingView";
import type { SlmData, ViewKey } from "./types";

const NAV_ITEMS: Array<{ key: ViewKey; label: string; path: string; title: string }> = [
  { key: "overview", label: "Overview", path: "/", title: "SLM-125M-Bio" },
  { key: "playground", label: "Playground", path: "/playground", title: "Playground - SLM-125M-Bio" },
  { key: "data", label: "Data", path: "/data", title: "Data - SLM-125M-Bio" },
  { key: "training", label: "Training", path: "/training", title: "Training - SLM-125M-Bio" },
  { key: "architecture", label: "Architecture", path: "/architecture", title: "Architecture - SLM-125M-Bio" },
  { key: "compute", label: "Compute", path: "/compute", title: "Compute - SLM-125M-Bio" },
];

function resolveViewFromUrl(): ViewKey {
  const cleanPath = window.location.pathname.replace(/\/+$/, "") || "/";
  const byPath = NAV_ITEMS.find((n) => n.path === cleanPath);
  if (byPath) return byPath.key;
  const legacyHash = window.location.hash.replace("#", "") as ViewKey;
  const byHash = NAV_ITEMS.find((n) => n.key === legacyHash);
  return byHash ? byHash.key : "overview";
}

type ThemeMode = "light" | "dark";

function resolveInitialMode(): ThemeMode {
  const attr = document.documentElement.dataset.mode;
  if (attr === "light" || attr === "dark") return attr;
  const saved = window.localStorage.getItem("slm-mode");
  if (saved === "light" || saved === "dark") return saved;
  return "dark";
}

function applyModeDom(mode: ThemeMode) {
  document.documentElement.dataset.mode = mode;
  window.localStorage.setItem("slm-mode", mode);
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", mode === "dark" ? "#101713" : "#f5f4ec");
}

export default function App() {
  const [view, setView] = useState<ViewKey>("overview");
  const [mode, setMode] = useState<ThemeMode>(() => resolveInitialMode());
  const [menuOpen, setMenuOpen] = useState(false);
  const [scrollProg, setScrollProg] = useState(0);
  const [data, setData] = useState<SlmData | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    const onScroll = () => {
      const h = document.documentElement.scrollHeight - window.innerHeight;
      setScrollProg(h > 0 ? Math.min(1, Math.max(0, window.scrollY / h)) : 0);
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, [view]);

  useEffect(() => {
    applyModeDom(mode);
  }, [mode]);

  const toggleMode = (e: React.MouseEvent<HTMLButtonElement>) => {
    const next: ThemeMode = mode === "dark" ? "light" : "dark";
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const doc = document as Document & {
      startViewTransition?: (cb: () => void) => { ready: Promise<void> };
    };
    if (!reduce && typeof doc.startViewTransition === "function") {
      const rect = e.currentTarget.getBoundingClientRect();
      const x = rect.left + rect.width / 2;
      const y = rect.top + rect.height / 2;
      const maxR = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));
      const vt = doc.startViewTransition(() => {
        applyModeDom(next);
        setMode(next);
      });
      void vt.ready.then(() => {
        document.documentElement.animate(
          { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${maxR}px at ${x}px ${y}px)`] },
          { duration: 420, easing: "cubic-bezier(0.22, 1, 0.36, 1)", pseudoElement: "::view-transition-new(root)" }
        );
      });
      return;
    }
    applyModeDom(next);
    setMode(next);
  };

  useEffect(() => {
    const syncRoute = () => {
      const next = resolveViewFromUrl();
      setView(next);
      const meta = NAV_ITEMS.find((n) => n.key === next);
      if (meta) document.title = meta.title;
      if (window.location.hash) {
        const targetPath = meta?.path ?? "/";
        window.history.replaceState({}, "", targetPath);
      }
    };
    syncRoute();
    window.addEventListener("popstate", syncRoute);
    return () => window.removeEventListener("popstate", syncRoute);
  }, []);

  useEffect(() => {
    fetch("/data/slm_data.json")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((json: SlmData) => setData(json))
      .catch((e) => setError(`Could not load metrics bundle: ${String(e)}`));
  }, []);

  const navigate = (next: ViewKey) => {
    const meta = NAV_ITEMS.find((n) => n.key === next) ?? NAV_ITEMS[0];
    setView(next);
    setMenuOpen(false);
    document.title = meta.title;
    if (window.location.pathname !== meta.path) {
      window.history.pushState({}, "", meta.path);
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <>
      <header className="topbar">
        <div className="shell topbar-inner">
          <a
            href="/"
            className="wordmark"
            aria-label="SLM-125M-Bio home"
            onClick={(e) => {
              e.preventDefault();
              navigate("overview");
            }}
          >
            <svg className="wordmark-mark" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path d="M5 7L12 5L19 12L12 19L5 17L12 12L5 7Z" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
              <path d="M5 7V17M12 5V19" stroke="currentColor" strokeWidth="1.2" opacity="0.55" />
              <circle cx="5" cy="7" r="2.2" fill="var(--color-paper)" stroke="currentColor" strokeWidth="1.5" />
              <circle cx="5" cy="17" r="2.2" fill="var(--color-paper)" stroke="currentColor" strokeWidth="1.5" />
              <circle cx="12" cy="5" r="2.2" fill="var(--tint-moss)" stroke="currentColor" strokeWidth="1.5" />
              <circle cx="12" cy="12" r="2.4" fill="var(--color-accent)" stroke="currentColor" strokeWidth="1.3" />
              <circle cx="12" cy="19" r="2.2" fill="var(--tint-moss)" stroke="currentColor" strokeWidth="1.5" />
              <circle cx="19" cy="12" r="2.3" fill="var(--color-paper)" stroke="currentColor" strokeWidth="1.5" />
            </svg>
            SLM-125M-Bio
          </a>

          <nav className={`nav-links${menuOpen ? " is-open" : ""}`} aria-label="Primary navigation">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.key}
                type="button"
                className="nav-btn"
                aria-current={view === item.key ? "page" : undefined}
                onClick={() => navigate(item.key)}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <div className="nav-right">
            <div className="nav-ext">
              <a href="https://github.com/sunnypandey00/slm-125m-bio" target="_blank" rel="noreferrer">
                GitHub
              </a>
              <a href="https://huggingface.co/Sunny8804" target="_blank" rel="noreferrer">
                Hugging Face
              </a>
            </div>

            <button
              type="button"
              className="theme-toggle"
              onClick={toggleMode}
              aria-label={mode === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              title={mode === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            >
              {mode === "dark" ? <Sun size={15} aria-hidden="true" /> : <Moon size={15} aria-hidden="true" />}
              <span className="theme-toggle-label">{mode === "dark" ? "Light" : "Dark"}</span>
            </button>

            <button
              type="button"
              className="menu-toggle"
              aria-label="Toggle navigation menu"
              aria-expanded={menuOpen}
              onClick={() => setMenuOpen((o) => !o)}
            >
              {menuOpen ? <X size={18} /> : <Menu size={18} />}
            </button>
          </div>
        </div>
        <div
          className="scroll-bar"
          aria-hidden="true"
          style={{ transform: `scaleX(${scrollProg})` }}
        />
      </header>

      <main>
        {error && (
          <section className="section section--open">
            <div className="shell">
              <p>{error}</p>
            </div>
          </section>
        )}

        {!data && !error && (
          <section className="section section--open">
            <div className="shell">
              <p>Loading measured analytics bundle...</p>
            </div>
          </section>
        )}

        {data && view === "overview" && <OverviewView data={data} onNavigate={navigate} />}
        {data && view === "playground" && <PlaygroundView data={data} />}
        {data && view === "data" && <DataView data={data} />}
        {data && view === "training" && <TrainingView data={data} />}
        {data && view === "architecture" && <ArchitectureView onNavigate={navigate} />}
        {data && view === "compute" && <ComputeView data={data} />}
      </main>

      <footer className="footer">
        <div className="shell footer-grid">
          <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-xs)" }}>
            <span style={{ fontFamily: "var(--font-display)", fontSize: "1.4rem", fontWeight: "var(--display-weight)", color: "var(--color-ink)" }}>
              SLM-125M-Bio
            </span>
            <p className="disclaimer-note">
              Built 100% from scratch for research and engineering study. Not medical advice.
            </p>
            <p className="disclaimer-note">
              © 2027{" "}
              <a href="https://github.com/sunnypandey00" target="_blank" rel="noreferrer" style={{ color: "var(--color-ink)", textDecoration: "underline", textUnderlineOffset: "3px" }}>
                Sunny Pandey
              </a>
              . Released under the Apache 2.0 License.
            </p>
          </div>
          <div className="footer-links">
            <a href="https://huggingface.co/Sunny8804/slm-125m-bio-base" target="_blank" rel="noreferrer">Base</a>
            <a href="https://huggingface.co/Sunny8804/slm-125m-bio-sft" target="_blank" rel="noreferrer">SFT</a>
            <a href="https://huggingface.co/Sunny8804/slm-125m-bio-dpo" target="_blank" rel="noreferrer">DPO</a>
            <a href="https://huggingface.co/Sunny8804/slm-125m-bio-grpo" target="_blank" rel="noreferrer">GRPO</a>
            <a href="https://huggingface.co/Sunny8804/slm-125m-bio-rlaif" target="_blank" rel="noreferrer">RLAIF + PPO</a>
            <a href="https://huggingface.co/Sunny8804/slm-125m-bio-raft" target="_blank" rel="noreferrer">RAFT</a>
            <a href="https://huggingface.co/datasets/Sunny8804/slm-125m-bio-posttrain" target="_blank" rel="noreferrer">Post-Training Dataset</a>
          </div>
        </div>
      </footer>
    </>
  );
}
