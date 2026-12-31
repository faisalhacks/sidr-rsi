"""Zero-dependency local HTTP server for the sidr-rsi research dashboard."""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import traceback
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"
WEB_DIR = PROJECT_ROOT / "web"
INDEX_HTML = WEB_DIR / "index.html"

MAX_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB
SAFE_RUN_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.json$")
SECRET_KEY_SUBSTRINGS = ("key", "token", "secret", "password", "auth", "bearer", "credential")
ALLOWED_DOMAINS = {"math", "sql", "all"}
ALLOWED_MODES = {"blinded", "unblinded", "both"}
ALLOWED_PROVIDERS = {
    "auto",
    "groq",
    "openrouter",
    "gemini",
    "nvidia",
    "openai",
    "anthropic",
    "ollama",
    "offline",
}


def _to_jsonable(obj: Any) -> Any:
    """Convert dataclasses, numpy scalars, Paths, etc. to JSON-safe Python values."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_jsonable(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _to_jsonable(obj.item())
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        return _to_jsonable(vars(obj))
    return str(obj)


def _sanitize_provider_info(raw: Any) -> list[dict[str, Any]]:
    """Return available provider metadata with zero secret values exposed."""
    out: list[dict[str, Any]] = []
    if raw is None:
        return out
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    for item in items:
        if isinstance(item, str):
            name = item.strip()
            if name:
                out.append({"name": name, "available": True})
        elif isinstance(item, dict):
            clean: dict[str, Any] = {}
            for k, v in item.items():
                kl = str(k).lower()
                if any(s in kl for s in SECRET_KEY_SUBSTRINGS) and kl not in {"has_key", "key_present", "env_var", "key_env"}:
                    continue
                if kl in {"env_var", "key_env"} and (isinstance(v, str) or v is None):
                    clean[k] = v
                elif isinstance(v, (str, int, float, bool)) or v is None:
                    # Extra guard: never emit something shaped like an API key.
                    if isinstance(v, str) and (
                        v.startswith(("sk-", "AIza", "gsk_", "nvapi-")) or len(v) > 120
                    ):
                        continue
                    clean[k] = v
            if clean:
                out.append(clean)
    return out


def _detect_providers() -> list[dict[str, Any]]:
    """Safely query sidr.llm_router.detect_available_providers() if implemented."""
    try:
        from sidr import llm_router  # type: ignore
    except Exception:
        return []
    fn = getattr(llm_router, "detect_available_providers", None)
    if not callable(fn):
        return []
    try:
        result = fn()
    except Exception:
        return []
    return _sanitize_provider_info(result)


def _compute_pareto_ids(candidates: list[dict[str, Any]], primary_metric: str) -> list[str]:
    """Exact Pareto frontier IDs: maximize primary_metric, minimize params_b."""
    pts: list[tuple[float, float, str]] = []
    for c in candidates:
        if c.get("entry_type") != "real_model_milestone":
            continue
        score = c.get(primary_metric)
        params = c.get("params_b")
        cid = c.get("id")
        if isinstance(score, (int, float)) and isinstance(params, (int, float)) and cid:
            pts.append((float(params), float(score), str(cid)))
    pts.sort(key=lambda t: (t[0], -t[1], t[2]))
    frontier: list[str] = []
    best_score = float("-inf")
    for _params, score, cid in pts:
        if score > best_score:
            frontier.append(cid)
            best_score = score
    return frontier


def _load_dataset_file(filename: str) -> dict[str, Any]:
    path = (DATA_DIR / filename).resolve()
    if path.parent != DATA_DIR.resolve() or not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {filename}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        primary = str(data.get("primary_metric") or "")
        candidates = data.get("candidates")
        if primary and isinstance(candidates, list) and "pareto_ids" not in data:
            data["pareto_ids"] = _compute_pareto_ids(candidates, primary)
    return data


def _load_lineage_file(filename: str) -> dict[str, Any]:
    path = (DATA_DIR / filename).resolve()
    if path.parent != DATA_DIR.resolve() or not path.is_file():
        return {"error": f"Lineage file not found: {filename}", "nodes": []}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        return {"error": f"Failed to parse {filename}: {exc}", "nodes": []}
    if not isinstance(data, dict):
        return {"error": f"Invalid lineage format in {filename}", "nodes": []}
    return data


def _load_all_lineages() -> dict[str, Any]:
    return {
        "math": _load_lineage_file("math_lineage_2021_2026.json"),
        "sql": _load_lineage_file("sql_lineage_2021_2026.json"),
    }


def _load_all_datasets() -> dict[str, Any]:
    return {
        "math": _load_dataset_file("math_lineage.json"),
        "sql": _load_dataset_file("sql_lineage.json"),
    }


def _validate_run_filename(raw_segment: str) -> tuple[bool, str, str]:
    """Strictly validate a single run filename against path traversal.

    Returns (ok, cleaned_name, error_message).
    """
    if not raw_segment:
        return False, "", "Missing run filename"
    lower_raw = raw_segment.lower()
    if any(tok in lower_raw for tok in ("%2f", "%5c", "%00", "..", "/", "\\", ":")):
        return False, "", "Invalid run filename: path traversal rejected"
    decoded = unquote(raw_segment)
    # Check double-encoded traversal attempts as well.
    decoded_twice = unquote(decoded)
    for candidate in (raw_segment, decoded, decoded_twice):
        if "\x00" in candidate or "/" in candidate or "\\" in candidate or ".." in candidate or ":" in candidate:
            return False, "", "Invalid run filename: path traversal rejected"
        if os.path.basename(candidate) != candidate:
            return False, "", "Invalid run filename"
    if not SAFE_RUN_FILENAME_RE.fullmatch(decoded):
        return False, "", "Invalid run filename: only safe *.json basenames allowed"
    return True, decoded, ""


def _resolve_safe_run_path(filename: str) -> Path:
    runs_root = RUNS_DIR.resolve()
    target = (runs_root / filename).resolve()
    if target.parent != runs_root:
        raise ValueError("Resolved path escapes runs directory")
    return target


def _infer_run_title(data: dict[str, Any], filename: str) -> str:
    run_type = str(data.get("run_type") or "")
    if run_type == "chain_backtest":
        domains = data.get("domains")
        if isinstance(domains, list) and domains:
            dom_str = ", ".join(str(d) for d in domains)
        elif isinstance(data.get("results"), dict) and data["results"]:
            dom_str = ", ".join(str(k) for k in data["results"].keys())
        else:
            dom_str = "all"
        return f"Chain Backtest (2021→2026) · {dom_str}"
    if run_type == "explore":
        goal = str(data.get("goal") or "").strip()
        return goal[:100] if goal else f"Explore: {filename}"
    if run_type == "backtest":
        domains = data.get("domains")
        if isinstance(domains, list) and domains:
            return f"Backtest ({', '.join(str(d) for d in domains)})"
        results = data.get("results")
        if isinstance(results, dict) and results:
            return f"Backtest ({', '.join(str(k) for k in results.keys())})"
        return f"Backtest: {filename}"
    return str(data.get("title") or data.get("run_id") or filename)


def _list_runs() -> list[dict[str, Any]]:
    if not RUNS_DIR.is_dir():
        return []
    runs_root = RUNS_DIR.resolve()
    items: list[tuple[str, float, dict[str, Any]]] = []
    for entry in RUNS_DIR.iterdir():
        if not entry.is_file() or entry.suffix.lower() != ".json":
            continue
        if not SAFE_RUN_FILENAME_RE.fullmatch(entry.name):
            continue
        try:
            resolved = entry.resolve()
            if resolved.parent != runs_root:
                continue
            stat = resolved.stat()
            with resolved.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                continue
        except Exception:
            continue
        ts = str(data.get("timestamp") or "")
        summary = {
            "filename": entry.name,
            "run_id": str(data.get("run_id") or entry.stem),
            "run_type": str(data.get("run_type") or "unknown"),
            "timestamp": ts or datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            "title": _infer_run_title(data, entry.name),
            "provider": str(data.get("provider") or "unknown"),
            "model_used": str(data.get("model_used") or ""),
        }
        items.append((summary["timestamp"], stat.st_mtime, summary))
    items.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [row[2] for row in items]


def _extract_run_and_filename(result: Any, prefix: str) -> tuple[str, dict[str, Any]]:
    """Normalize return value from run_backtest / run_explore."""
    if isinstance(result, tuple) and len(result) == 2:
        first, second = result
        if isinstance(first, (str, Path)) and not isinstance(second, (str, Path)):
            filename = Path(first).name
            run_dict = _to_jsonable(second)
            return filename, run_dict
        if isinstance(second, (str, Path)):
            filename = Path(second).name
            run_dict = _to_jsonable(first)
            return filename, run_dict
    run_dict = _to_jsonable(result)
    if not isinstance(run_dict, dict):
        raise RuntimeError(f"Unexpected return type from {prefix}: {type(result).__name__}")
    filename = ""
    for key in ("filename", "output_file", "saved_path", "path"):
        val = run_dict.get(key)
        if isinstance(val, str) and val.endswith(".json"):
            filename = Path(val).name
            break
    if not filename:
        run_id = str(run_dict.get("run_id") or "")
        # Try matching newest file in runs/ with same run_id.
        if run_id and RUNS_DIR.is_dir():
            for summary in _list_runs():
                if summary["run_id"] == run_id:
                    filename = summary["filename"]
                    break
        if not filename:
            safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
            filename = f"{prefix}_{safe_id}.json" if not safe_id.startswith(prefix) else f"{safe_id}.json"
            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            out_path = _resolve_safe_run_path(filename)
            with out_path.open("w", encoding="utf-8") as fh:
                json.dump(run_dict, fh, indent=2)
    return filename, run_dict


def _call_with_supported_kwargs(fn: Any, candidate_kwargs: dict[str, Any]) -> Any:
    """Invoke engine function passing only parameters accepted by its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return fn(**candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return fn(**filtered)


def _clamp_int(value: Any, default: int, lo: int, hi: int, name: str) -> int:
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' must be an integer") from exc
    if parsed < lo or parsed > hi:
        raise ValueError(f"Parameter '{name}' must be between {lo} and {hi}")
    return parsed


def _run_backtest_request(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    domain = str(payload.get("domain") or "all").strip().lower()
    if domain not in ALLOWED_DOMAINS:
        raise ValueError(f"Invalid domain '{domain}'. Expected one of: math, sql, all")
    mode = str(payload.get("mode") or "both").strip().lower()
    if mode not in ALLOWED_MODES:
        raise ValueError(f"Invalid mode '{mode}'. Expected one of: blinded, unblinded, both")
    provider = str(payload.get("provider") or "auto").strip().lower()
    if provider not in ALLOWED_PROVIDERS:
        raise ValueError(f"Invalid provider '{provider}'")

    from sidr import backtest  # type: ignore

    fn = getattr(backtest, "run_backtest", None)
    if not callable(fn):
        raise RuntimeError("sidr.backtest.run_backtest is not available")

    domains_list = ["math", "sql"] if domain == "all" else [domain]
    kwargs: dict[str, Any] = {
        "domains": domains_list,
        "domain": domain,
        "mode": mode,
        "provider": provider,
        "output_dir": RUNS_DIR,
        "runs_dir": RUNS_DIR,
    }
    env_file = payload.get("env_file")
    if isinstance(env_file, str) and env_file.strip():
        kwargs["env_file"] = env_file.strip()
    elif os.environ.get("SIDR_ENV_FILE"):
        kwargs["env_file"] = os.environ["SIDR_ENV_FILE"]

    result = _call_with_supported_kwargs(fn, kwargs)
    return _extract_run_and_filename(result, "backtest")


def _clamp_float(value: Any, default: float, lo: float, hi: float, name: str) -> float:
    if value is None or value == "":
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' must be a number") from exc
    if not math.isfinite(parsed) or parsed < lo or parsed > hi:
        raise ValueError(f"Parameter '{name}' must be between {lo} and {hi}")
    return parsed


def _run_chain_backtest_request(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    domain = str(payload.get("domain") or "all").strip().lower()
    if domain not in ALLOWED_DOMAINS:
        raise ValueError(f"Invalid domain '{domain}'. Expected one of: math, sql, all")
    chain_depth = _clamp_int(payload.get("chain_depth"), 3, 1, 5, "chain_depth")
    branch_factor = _clamp_int(payload.get("branch_factor"), 3, 1, 6, "branch_factor")
    seed_top = _clamp_int(payload.get("seed_top"), 2, 1, 4, "seed_top")
    prune_threshold = _clamp_float(payload.get("prune_threshold"), 5.8, 0.0, 10.0, "prune_threshold")
    provider = str(payload.get("provider") or "auto").strip().lower()
    if provider not in ALLOWED_PROVIDERS:
        raise ValueError(f"Invalid provider '{provider}'")

    from sidr import chain_backtest  # type: ignore

    fn = getattr(chain_backtest, "run_chain_backtest", None)
    if not callable(fn):
        raise RuntimeError("sidr.chain_backtest.run_chain_backtest is not available")

    domains_list = ["math", "sql"] if domain == "all" else [domain]
    kwargs: dict[str, Any] = {
        "domains": domains_list,
        "domain": domain,
        "chain_depth": chain_depth,
        "branch_factor": branch_factor,
        "seed_top": seed_top,
        "prune_threshold": prune_threshold,
        "provider": provider,
        "output_dir": RUNS_DIR,
        "runs_dir": RUNS_DIR,
    }
    env_file = payload.get("env_file")
    if isinstance(env_file, str) and env_file.strip():
        kwargs["env_file"] = env_file.strip()
    elif os.environ.get("SIDR_ENV_FILE"):
        kwargs["env_file"] = os.environ["SIDR_ENV_FILE"]

    result = _call_with_supported_kwargs(fn, kwargs)
    return _extract_run_and_filename(result, "chain_backtest")


def _run_explore_request(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    goal = str(payload.get("goal") or "").strip()
    if len(goal) < 4:
        raise ValueError("Parameter 'goal' must be at least 4 characters")
    if len(goal) > 600:
        raise ValueError("Parameter 'goal' must be at most 600 characters")
    max_depth = _clamp_int(payload.get("max_depth"), 2, 1, 4, "max_depth")
    branch_factor = _clamp_int(payload.get("branch_factor"), 3, 1, 6, "branch_factor")
    seed_top = _clamp_int(payload.get("seed_top"), 2, 1, 4, "seed_top")
    provider = str(payload.get("provider") or "auto").strip().lower()
    if provider not in ALLOWED_PROVIDERS:
        raise ValueError(f"Invalid provider '{provider}'")

    from sidr import tree_engine  # type: ignore

    fn = getattr(tree_engine, "run_explore", None)
    if not callable(fn):
        raise RuntimeError("sidr.tree_engine.run_explore is not available")

    kwargs: dict[str, Any] = {
        "goal": goal,
        "max_depth": max_depth,
        "branch_factor": branch_factor,
        "seed_top": seed_top,
        "provider": provider,
        "output_dir": RUNS_DIR,
        "runs_dir": RUNS_DIR,
    }
    env_file = payload.get("env_file")
    if isinstance(env_file, str) and env_file.strip():
        kwargs["env_file"] = env_file.strip()
    elif os.environ.get("SIDR_ENV_FILE"):
        kwargs["env_file"] = os.environ["SIDR_ENV_FILE"]

    result = _call_with_supported_kwargs(fn, kwargs)
    return _extract_run_and_filename(result, "explore")


class SidrHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class SidrRequestHandler(BaseHTTPRequestHandler):
    server_version = "sidr-rsi/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep console output crisp and non-noisy during tests/runs.
        if os.environ.get("SIDR_SERVER_QUIET") == "1":
            return
        super().log_message(format, *args)

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        cache_control: str = "no-store",
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def _send_json(self, status: int, payload: Any) -> None:
        safe = _to_jsonable(payload)
        raw = json.dumps(safe, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            return {}
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError("Request body size out of allowed bounds")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            if not INDEX_HTML.is_file():
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"ok": False, "error": "Dashboard file web/index.html not found"},
                )
                return
            try:
                html = INDEX_HTML.read_bytes()
            except OSError:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": "Failed to read dashboard HTML"},
                )
                return
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html, cache_control="no-cache")
            return

        if path == "/favicon.ico":
            self._send_bytes(HTTPStatus.NO_CONTENT, "image/x-icon", b"")
            return

        if path == "/api/health":
            providers = _detect_providers()
            runs_count = len(_list_runs())
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "service": "sidr-rsi",
                    "providers": providers,
                    "runs_count": runs_count,
                },
            )
            return

        if path == "/api/datasets":
            try:
                datasets = _load_all_datasets()
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": f"Failed to load datasets: {exc}"},
                )
                return
            self._send_json(HTTPStatus.OK, datasets)
            return

        if path == "/api/lineages":
            try:
                lineages = _load_all_lineages()
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": f"Failed to load lineages: {exc}"},
                )
                return
            self._send_json(HTTPStatus.OK, lineages)
            return

        if path == "/api/runs":
            try:
                runs = _list_runs()
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": f"Failed to list runs: {exc}"},
                )
                return
            self._send_json(HTTPStatus.OK, {"runs": runs})
            return

        if path.startswith("/api/runs/"):
            raw_segment = path[len("/api/runs/") :]
            ok, filename, err = _validate_run_filename(raw_segment)
            if not ok:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": err})
                return
            try:
                target = _resolve_safe_run_path(filename)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            if not target.is_file():
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"ok": False, "error": f"Run not found: {filename}"},
                )
                return
            try:
                with target.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": f"Failed to read run JSON: {exc}"},
                )
                return
            self._send_json(HTTPStatus.OK, data)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        path = parsed.path

        if path not in ("/api/run/backtest", "/api/run/explore", "/api/run/chain-backtest"):
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {path}"})
            return

        try:
            payload = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return

        try:
            if path == "/api/run/backtest":
                filename, run_data = _run_backtest_request(payload)
            elif path == "/api/run/chain-backtest":
                filename, run_data = _run_chain_backtest_request(payload)
            else:
                filename, run_data = _run_explore_request(payload)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            # Avoid printing secrets or huge traces to HTTP response.
            if os.environ.get("SIDR_DEBUG") == "1":
                traceback.print_exc()
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": err_msg})
            return

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "filename": filename,
                "run": run_data,
            },
        )

    def do_PUT(self) -> None:  # noqa: N802
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"ok": False, "error": "Method not allowed"})

    def do_DELETE(self) -> None:  # noqa: N802
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"ok": False, "error": "Method not allowed"})


def create_server(host: str = "127.0.0.1", port: int = 8765) -> SidrHTTPServer:
    """Create and bind a SidrHTTPServer instance (useful for tests with port=0)."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return SidrHTTPServer((host, int(port)), SidrRequestHandler)


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the local sidr-rsi dashboard server until interrupted."""
    server = create_server(host=host, port=port)
    bound_host, bound_port = server.server_address[:2]
    print(f"sidr-rsi dashboard listening on http://{bound_host}:{bound_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down sidr-rsi dashboard.")
    finally:
        server.server_close()


if __name__ == "__main__":
    env_port = os.environ.get("PORT", "8765")
    serve(host=os.environ.get("HOST", "127.0.0.1"), port=int(env_port))
