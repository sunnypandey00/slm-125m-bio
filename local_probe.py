from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request

# Add project path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cleaning
import config


def fetch_json(url: str) -> dict:
    # Fetch JSON payload
    req = urllib.request.Request(url, headers={"User-Agent": config.PROJECT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def fetch_rows(hf_id: str, cfg: str, split: str, length: int = 50) -> list[dict]:
    # Fetch sample rows
    params = urllib.parse.urlencode(
        {"dataset": hf_id, "config": cfg, "split": split, "offset": 0, "length": length}
    )
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    data = fetch_json(url)
    return [r["row"] for r in data.get("rows", [])]


def probe_sources(sample_size: int = 50) -> dict:
    # Run local probe
    results: dict[str, dict] = {}
    for s in config.DATA_MIX:
        cfg = s.config_name or "default"
        info = fetch_json(f"https://datasets-server.huggingface.co/info?dataset={s.hf_id}")
        ds_info = info.get("dataset_info", {})
        total_rows = ds_info.get(cfg, {}).get("splits", {}).get(s.split, {}).get("num_examples", 0)
        rows = fetch_rows(s.hf_id, cfg, s.split, sample_size)

        kept = raw_chars = clean_chars = bp_total = 0
        reasons: dict[str, int] = {}
        previews: list[dict] = []

        for idx, row in enumerate(rows):
            text = str(row.get(s.text_field) or "")
            res = cleaning.clean_document(text)
            raw_chars += res.raw_chars
            bp_total += res.boilerplate_lines
            reasons[res.reason] = reasons.get(res.reason, 0) + 1
            if res.kept:
                kept += 1
                clean_chars += res.clean_chars
            if idx < 2:
                previews.append(
                    {
                        "raw_chars": res.raw_chars,
                        "clean_chars": res.clean_chars,
                        "bp_removed": res.boilerplate_lines,
                        "reason": res.reason,
                        "excerpt": (res.text if res.kept else text)[:220].replace("\n", " "),
                    }
                )

        avg_raw = raw_chars / max(1, len(rows))
        avg_clean = clean_chars / max(1, len(rows))
        est_tokens = int(total_rows * avg_clean / config.CHARS_PER_TOKEN) if total_rows else 0
        results[s.name] = {
            "hf_id": s.hf_id,
            "config": cfg,
            "split": s.split,
            "total_rows": total_rows,
            "sampled": len(rows),
            "kept": kept,
            "keep_rate": round(kept / max(1, len(rows)), 4),
            "avg_raw_chars": round(avg_raw, 1),
            "avg_clean_chars": round(avg_clean, 1),
            "boilerplate_lines": bp_total,
            "est_clean_tokens": est_tokens,
            "target_budget": s.token_budget,
            "reasons": reasons,
            "previews": previews,
        }
        print(
            f"{s.name:<18} rows={total_rows:>13,} keep={kept}/{len(rows)} "
            f"avg_clean={avg_clean:>8,.0f} ch est={est_tokens/1e9:>6.2f}B "
            f"budget={s.token_budget/1e6:>4.0f}M reasons={reasons}"
        )
        for p in previews[:1]:
            print(f"  sample[{p['reason']} raw={p['raw_chars']} clean={p['clean_chars']}]: {p['excerpt']}")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analytics")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "phase0_local_probe.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Saved {out_path}")
    return results


def verify_hf_token() -> None:
    # Verify HF auth
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env.local")
    token = ""
    with open(env_path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("HUGGINGFACE_TOKEN="):
                token = line.split("=", 1)[1].strip()
    if not token:
        print("HF_AUTH: MISSING")
        return
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    who = api.whoami()
    print(f"HF_AUTH: OK user={who.get('name')} role={who.get('auth', {}).get('accessToken', {}).get('role')}")


if __name__ == "__main__":
    verify_hf_token()
    probe_sources(50)
