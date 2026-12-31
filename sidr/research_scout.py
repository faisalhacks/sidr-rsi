"""Live prior-art & Hugging Face lineage scout for sidr-rsi (zero browser overhead, $0 HTTP).

Closes the gap exposed by Rounds 1-6: before proposing or branching hypotheses, fetch:
  1. Recent arXiv papers matching the goal/mechanism (title, date, id, summary snippet)
  2. OpenAlex citation-ranked papers (free public API)
  3. Live Hugging Face model config metadata (tie_word_embeddings, eos_token_id, vocab, gated, sha)

Uses Python stdlib `urllib` only — works on any machine with zero extra dependencies.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List


def _get_json(url: str, timeout: float = 10.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "sidr-rsi-scout/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search_arxiv(query: str, max_results: int = 6, timeout: float = 10.0) -> List[Dict[str, Any]]:
    terms = [t.strip() for t in query.split() if len(t.strip()) >= 2]
    expr = " AND ".join(f'all:"{t}"' for t in terms[:6]) if terms else f'all:"{query}"'
    q = urllib.parse.quote(expr)
    url = f"http://export.arxiv.org/api/query?search_query={q}&start=0&max_results={max_results}&sortBy=relevance&sortOrder=descending"
    req = urllib.request.Request(url, headers={"User-Agent": "sidr-rsi-scout/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    items: List[Dict[str, Any]] = []
    for entry in root.findall("a:entry", ns):
        aid = (entry.findtext("a:id", "", ns) or "").strip().split("/")[-1]
        title = " ".join((entry.findtext("a:title", "", ns) or "").split())
        published = (entry.findtext("a:published", "", ns) or "")[:10]
        summary = " ".join((entry.findtext("a:summary", "", ns) or "").split())[:320]
        items.append({"arxiv_id": aid, "published": published, "title": title, "summary": summary})
    return items


def search_openalex(query: str, max_results: int = 6, timeout: float = 10.0) -> List[Dict[str, Any]]:
    q = urllib.parse.quote(query)
    url = f"https://api.openalex.org/works?search={q}&sort=cited_by_count:desc&per-page={max_results}"
    data = _get_json(url, timeout=timeout)
    items: List[Dict[str, Any]] = []
    for w in data.get("results", []):
        items.append({
            "id": w.get("id", ""),
            "year": w.get("publication_year"),
            "citations": w.get("cited_by_count", 0),
            "title": w.get("title", ""),
            "doi": w.get("doi"),
        })
    return items


def inspect_hf_model(repo_id: str, timeout: float = 10.0) -> Dict[str, Any]:
    meta = _get_json(f"https://huggingface.co/api/models/{repo_id}", timeout=timeout)
    cfg = _get_json(f"https://huggingface.co/{repo_id}/raw/main/config.json", timeout=timeout)
    return {
        "repo_id": repo_id,
        "sha": (meta.get("sha") or "")[:10],
        "gated": bool(meta.get("gated", False)),
        "downloads": meta.get("downloads", 0),
        "architectures": cfg.get("architectures"),
        "hidden_size": cfg.get("hidden_size"),
        "num_hidden_layers": cfg.get("num_hidden_layers"),
        "vocab_size": cfg.get("vocab_size"),
        "tie_word_embeddings": cfg.get("tie_word_embeddings"),
        "eos_token_id": cfg.get("eos_token_id"),
        "bos_token_id": cfg.get("bos_token_id"),
        "base_model_tag": (meta.get("cardData") or {}).get("base_model"),
    }


def scout_brief(query: str, repo_ids: List[str] | None = None, max_results: int = 5) -> Dict[str, Any]:
    out: Dict[str, Any] = {"query": query, "arxiv": [], "openalex": [], "hf_models": [], "errors": []}
    try:
        out["arxiv"] = search_arxiv(query, max_results=max_results)
    except Exception as exc:
        out["errors"].append(f"arxiv: {exc}")
    try:
        out["openalex"] = search_openalex(query, max_results=max_results)
    except Exception as exc:
        out["errors"].append(f"openalex: {exc}")
    for rid in repo_ids or []:
        try:
            out["hf_models"].append(inspect_hf_model(rid))
        except Exception as exc:
            out["errors"].append(f"hf[{rid}]: {exc}")
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="sidr-rsi live literature & HF config scout")
    p.add_argument("query", help="Search query")
    p.add_argument("--repos", nargs="*", default=[], help="Optional HF repo IDs to inspect")
    p.add_argument("--n", type=int, default=5)
    a = p.parse_args()
    print(json.dumps(scout_brief(a.query, a.repos, a.n), indent=2))
