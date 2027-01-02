"""Opt-in Claude-Mem worker client and agent tools for npcpy.

Connects to a local ``thedotmack/claude-mem`` worker HTTP API
(default ``http://127.0.0.1:37777``) using only Python standard-library
networking so no extra runtime dependencies are introduced and existing
``npcpy`` memory backends remain untouched unless explicitly opted into.

See https://github.com/thedotmack/claude-mem for worker details.
"""

import http.client
import ipaddress
import json
import os
import re
import urllib.parse
from typing import Any, Callable, Dict, List, Optional

DEFAULT_CLAUDE_MEM_URL = "http://127.0.0.1:37777"
CLAUDE_MEM_USER_AGENT = "claude-mem-npcpy/0.1.0"
DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB
MIN_SEMANTIC_QUERY_LENGTH = 3

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_PRIVATE_TAG_RE = re.compile(r"<(/?)private(?=\s|>)[^>]*>", re.IGNORECASE)
_PRIVATE_KEY_CLOSED_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.IGNORECASE | re.DOTALL,
)
_PRIVATE_KEY_UNCLOSED_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*$",
    re.IGNORECASE | re.DOTALL,
)
_BEARER_RE = re.compile(r"\bbearer\s+[A-Za-z0-9\-._~+/=]+", re.IGNORECASE)
_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{8,}|github_pat_[A-Za-z0-9_]{8,})"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{12,}"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{12,}"),
    re.compile(r"\bxox[bpas]-[0-9A-Za-z-]{8,}"),
)
_OBS_ID_RE = re.compile(r"(?<![A-Za-z0-9_])#(\d+)\b")


def _validate_project(project: Optional[str]) -> str:
    """Fail closed when ``project`` is missing, non-string, empty, or whitespace."""
    if not isinstance(project, str) or not project.strip():
        raise ValueError(
            "project is required and must be a non-empty string for Claude-Mem isolation."
        )
    return project.strip()


def _validate_base_url(
    base_url: str, allow_remote: bool = False
) -> urllib.parse.SplitResult:
    """Validate worker base URL and enforce loopback isolation by default."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty HTTP(S) URL.")

    parsed = urllib.parse.urlsplit(base_url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported URL scheme {parsed.scheme!r}; expected http or https."
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url must not contain embedded credentials.")
    if parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain query or fragment components.")

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("base_url must include a valid hostname.")

    # Touching parsed.port validates numeric range 1..65535 when present.
    _ = parsed.port

    if not allow_remote and not _is_loopback_host(host):
        raise ValueError(
            f"Refusing non-loopback Claude-Mem URL host {host!r}; "
            "pass allow_remote=True to override."
        )

    return parsed


def _is_loopback_host(host: str) -> bool:
    if host in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def strip_private_tags(text: str) -> str:
    """Strip nested and unclosed ``<private>`` tags iteratively to fixed point.

    Any unclosed ``<private>`` tag redacts from that tag through EOF so that
    truncated or nested/reconstructed tags (for example
    ``<pri<private>x</private>vate>``) cannot leak sensitive text.
    """
    if not text:
        return ""

    current = text
    while True:
        out_parts: List[str] = []
        depth = 0
        cursor = 0

        for match in _PRIVATE_TAG_RE.finditer(current):
            if depth == 0 and match.start() > cursor:
                out_parts.append(current[cursor : match.start()])

            is_closing = match.group(1) == "/"
            if is_closing:
                if depth > 0:
                    depth -= 1
            else:
                depth += 1

            cursor = match.end()

        if depth == 0 and cursor < len(current):
            out_parts.append(current[cursor:])

        next_text = "".join(out_parts)
        if next_text == current:
            return next_text
        current = next_text


def scrub_secrets(text: str) -> str:
    """Scrub Bearer tokens, private key blocks, and common API key patterns."""
    if not text:
        return ""

    cleaned = _PRIVATE_KEY_CLOSED_RE.sub("[REDACTED_PRIVATE_KEY]", text)
    cleaned = _PRIVATE_KEY_UNCLOSED_RE.sub("[REDACTED_PRIVATE_KEY]", cleaned)
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def redact_text(text: str) -> str:
    """Apply fixed-point ``<private>`` tag removal and secret scrubbing."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    redacted = strip_private_tags(text)
    redacted = scrub_secrets(redacted)
    redacted = strip_private_tags(redacted)
    return redacted


def redact_metadata(value: Any) -> Any:
    """Recursively redact ``<private>`` tags and secrets across metadata."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        redacted_dict: Dict[str, Any] = {}
        for k, v in value.items():
            redacted_key = redact_text(str(k)).strip()
            if not redacted_key:
                redacted_key = "[REDACTED]"
            redacted_dict[redacted_key] = redact_metadata(v)
        return redacted_dict
    if isinstance(value, (list, tuple)):
        return [redact_metadata(item) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_text(str(value))


def parse_observation_ids(text: str) -> List[int]:
    """Parse unique ``#<id>`` observation IDs from semantic or timeline text."""
    if not isinstance(text, str) or not text:
        return []
    seen = set()
    ids: List[int] = []
    for raw in _OBS_ID_RE.findall(text):
        obs_id = int(raw)
        if obs_id > 0 and obs_id not in seen:
            seen.add(obs_id)
            ids.append(obs_id)
    return ids


def _filter_by_project(items: Any, project: str) -> List[Dict[str, Any]]:
    """Defensively filter worker read items to those belonging to ``project``."""
    if not isinstance(items, list):
        return []
    filtered: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if "project" in item and item["project"] != project:
            continue
        filtered.append(item)
    return filtered


class ClaudeMemClient:
    """Opt-in HTTP client for the local ``thedotmack/claude-mem`` worker API."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        token: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        allow_remote: bool = False,
    ) -> None:
        resolved_url = (
            base_url
            if base_url is not None
            else os.environ.get("CLAUDE_MEM_URL", DEFAULT_CLAUDE_MEM_URL)
        )
        self._parsed_url = _validate_base_url(resolved_url, allow_remote=allow_remote)
        self.base_url = f"{self._parsed_url.scheme.lower()}://{self._parsed_url.netloc}"
        self._base_path = self._parsed_url.path.rstrip("/")

        if token is None:
            token = os.environ.get("CLAUDE_MEM_TOKEN")
        self._token = (
            token.strip() if isinstance(token, str) and token.strip() else None
        )

        if timeout <= 0:
            raise ValueError("timeout must be greater than 0.")
        if max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be greater than 0.")

        self.timeout = float(timeout)
        self.max_response_bytes = int(max_response_bytes)
        self.allow_remote = bool(allow_remote)

    def _build_headers(
        self, has_body: bool = False, include_auth: bool = True
    ) -> Dict[str, str]:
        headers: Dict[str, str] = {
            "User-Agent": CLAUDE_MEM_USER_AGENT,
            "Accept": "application/json",
        }
        if has_body:
            headers["Content-Type"] = "application/json"
        if include_auth and self._token:
            headers["X-Claude-Mem-Token"] = self._token
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        body: Optional[Dict[str, Any]] = None,
        include_auth: bool = True,
    ) -> Dict[str, Any]:
        """Execute an HTTP request without redirects, .netrc, or proxy env leakage."""
        full_path = f"{self._base_path}{path}"
        if params:
            encoded_params = urllib.parse.urlencode(
                [(k, v) for k, v in params.items() if v is not None]
            )
            if encoded_params:
                full_path = f"{full_path}?{encoded_params}"

        payload_bytes: Optional[bytes] = None
        if body is not None:
            payload_bytes = json.dumps(body).encode("utf-8")

        headers = self._build_headers(
            has_body=payload_bytes is not None,
            include_auth=include_auth,
        )

        host = self._parsed_url.hostname or "127.0.0.1"
        port = self._parsed_url.port
        scheme = self._parsed_url.scheme.lower()
        conn: Optional[http.client.HTTPConnection] = None

        try:
            if scheme == "https":
                conn = http.client.HTTPSConnection(
                    host, port=port, timeout=self.timeout
                )
            else:
                conn = http.client.HTTPConnection(host, port=port, timeout=self.timeout)

            conn.request(method, full_path, body=payload_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read(self.max_response_bytes + 1)

            if len(raw) > self.max_response_bytes:
                return {
                    "ok": False,
                    "status": "error",
                    "error": f"Response exceeded {self.max_response_bytes} byte limit.",
                }

            if 300 <= resp.status < 400:
                return {
                    "ok": False,
                    "status": "error",
                    "http_status": resp.status,
                    "error": f"Redirect responses are disabled (HTTP {resp.status}).",
                }

            if resp.status < 200 or resp.status >= 300:
                return {
                    "ok": False,
                    "status": "error",
                    "http_status": resp.status,
                    "error": f"Claude-Mem worker returned HTTP {resp.status}.",
                }

            text = raw.decode("utf-8", errors="replace")
            if not text.strip():
                return {"ok": True, "data": {}}

            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                return {
                    "ok": False,
                    "status": "error",
                    "error": f"Invalid JSON from Claude-Mem worker: {exc}",
                }

            return {"ok": True, "data": parsed}
        except (OSError, http.client.HTTPException, ValueError) as exc:
            return {
                "ok": False,
                "status": "offline",
                "error": str(exc) or exc.__class__.__name__,
            }
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def health(self) -> Dict[str, Any]:
        """Probe ``GET /api/health``; returns structured offline dict on failure."""
        res = self._request_json("GET", "/api/health", include_auth=False)
        if not res["ok"]:
            return {
                "ok": False,
                "status": res.get("status", "offline"),
                "error": res.get("error", "Worker unreachable."),
            }
        data = res["data"]
        if isinstance(data, dict):
            return {"ok": True, **data}
        return {"ok": True, "data": data}

    def search(
        self,
        query: str,
        project: str,
        limit: int = 10,
        memory_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Step 1 index discovery via ``GET /api/search?format=json``."""
        clean_project = _validate_project(project)
        if not isinstance(query, str):
            raise ValueError("query must be a string.")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")

        params: Dict[str, Any] = {
            "query": query,
            "project": clean_project,
            "limit": limit,
            "format": "json",
        }
        if isinstance(memory_type, str) and memory_type.strip():
            params["type"] = memory_type.strip()

        res = self._request_json("GET", "/api/search", params=params)
        if not res["ok"]:
            return {
                "ok": False,
                "status": res.get("status", "offline"),
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
                "query": query,
                "error": res.get("error", "Worker unreachable."),
            }

        data = res["data"] if isinstance(res["data"], dict) else {}
        observations = _filter_by_project(data.get("observations"), clean_project)
        sessions = _filter_by_project(data.get("sessions"), clean_project)
        prompts = _filter_by_project(data.get("prompts"), clean_project)
        return {
            "ok": True,
            "observations": observations,
            "sessions": sessions,
            "prompts": prompts,
            "totalResults": len(observations) + len(sessions) + len(prompts),
            "query": data.get("query", query),
        }

    def semantic_search(
        self,
        query: str,
        project: str,
        limit: int = 10,
    ) -> Dict[str, Any]:
        """Step 1b semantic fallback via ``POST /api/context/semantic``.

        Only invokes the network endpoint when ``len(query.strip()) >= 3``.
        """
        clean_project = _validate_project(project)
        if not isinstance(query, str):
            raise ValueError("query must be a string.")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")

        stripped_query = query.strip()
        if len(stripped_query) < MIN_SEMANTIC_QUERY_LENGTH:
            return {
                "ok": True,
                "skipped": True,
                "context": "",
                "count": 0,
                "ids": [],
            }

        res = self._request_json(
            "POST",
            "/api/context/semantic",
            body={
                "q": stripped_query,
                "project": clean_project,
                "limit": limit,
                "format": "index",
            },
        )
        if not res["ok"]:
            return {
                "ok": False,
                "status": res.get("status", "offline"),
                "context": "",
                "count": 0,
                "ids": [],
                "error": res.get("error", "Worker unreachable."),
            }

        data = res["data"] if isinstance(res["data"], dict) else {}
        context = data.get("context", "")
        if not isinstance(context, str):
            context = ""
        ids = parse_observation_ids(context)
        raw_count = data.get("count", len(ids))
        count = (
            raw_count
            if isinstance(raw_count, int) and not isinstance(raw_count, bool)
            else len(ids)
        )
        return {
            "ok": True,
            "context": context,
            "count": count,
            "ids": ids,
        }

    def timeline(
        self,
        project: str,
        anchor: Optional[int] = None,
        query: Optional[str] = None,
        depth_before: int = 3,
        depth_after: int = 3,
    ) -> Dict[str, Any]:
        """Step 2 chronological context via ``GET /api/timeline``.

        Enforces strict ``anchor`` XOR ``query`` mutual exclusivity before
        making any network call.
        """
        clean_project = _validate_project(project)

        has_anchor = anchor is not None
        clean_query = query.strip() if isinstance(query, str) else None
        if query is not None and not isinstance(query, str):
            raise ValueError("query must be a string when provided.")
        has_query = bool(clean_query)

        if has_anchor == has_query:
            raise ValueError(
                "Specify exactly one of 'anchor' or non-empty 'query' (XOR)."
            )

        if has_anchor:
            if isinstance(anchor, bool) or not isinstance(anchor, int) or anchor <= 0:
                raise ValueError("anchor must be a positive integer.")

        if (
            isinstance(depth_before, bool)
            or not isinstance(depth_before, int)
            or depth_before < 0
        ):
            raise ValueError("depth_before must be a non-negative integer.")
        if (
            isinstance(depth_after, bool)
            or not isinstance(depth_after, int)
            or depth_after < 0
        ):
            raise ValueError("depth_after must be a non-negative integer.")

        params: Dict[str, Any] = {
            "project": clean_project,
            "depth_before": depth_before,
            "depth_after": depth_after,
        }
        if has_anchor:
            params["anchor"] = anchor
        else:
            params["query"] = clean_query

        res = self._request_json("GET", "/api/timeline", params=params)
        if not res["ok"]:
            return {
                "ok": False,
                "status": res.get("status", "offline"),
                "text": "",
                "ids": [],
                "content": [],
                "error": res.get("error", "Worker unreachable."),
            }

        data = res["data"] if isinstance(res["data"], dict) else {}
        content = data.get("content", [])
        text_parts: List[str] = []
        if isinstance(content, list):
            for entry in content:
                if isinstance(entry, dict) and isinstance(entry.get("text"), str):
                    text_parts.append(entry["text"])
        timeline_text = "\n".join(text_parts)
        return {
            "ok": True,
            "text": timeline_text,
            "ids": parse_observation_ids(timeline_text),
            "content": content if isinstance(content, list) else [],
        }

    def get_observations(
        self,
        ids: List[int],
        project: str,
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Step 3 full observations via ``POST /api/observations/batch``.

        Always passes ``countAccess: False`` for automated reads and tolerates
        both JSON list and ``{"observations": [...]}`` response shapes.
        """
        clean_project = _validate_project(project)
        if not isinstance(ids, list):
            raise ValueError("ids must be a list of positive integers.")

        clean_ids: List[int] = []
        for item in ids:
            if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
                raise ValueError("Each id in ids must be a positive integer.")
            if item not in clean_ids:
                clean_ids.append(item)

        if not clean_ids:
            return {"ok": True, "observations": []}

        resolved_limit = limit if limit is not None else len(clean_ids)
        if (
            isinstance(resolved_limit, bool)
            or not isinstance(resolved_limit, int)
            or resolved_limit <= 0
        ):
            raise ValueError("limit must be a positive integer.")

        res = self._request_json(
            "POST",
            "/api/observations/batch",
            body={
                "ids": clean_ids,
                "project": clean_project,
                "countAccess": False,
                "limit": resolved_limit,
            },
        )
        if not res["ok"]:
            return {
                "ok": False,
                "status": res.get("status", "offline"),
                "observations": [],
                "error": res.get("error", "Worker unreachable."),
            }

        data = res["data"]
        if isinstance(data, list):
            raw_observations = data
        elif isinstance(data, dict):
            raw_observations = data.get("observations", [])
        else:
            raw_observations = []

        return {
            "ok": True,
            "observations": _filter_by_project(raw_observations, clean_project),
        }

    def recall(
        self,
        query: str,
        project: str,
        limit: int = 10,
        memory_type: Optional[str] = None,
        include_timeline: bool = True,
        depth_before: int = 3,
        depth_after: int = 3,
    ) -> Dict[str, Any]:
        """Run 3-step progressive disclosure: search (+ semantic) -> timeline -> batch."""
        clean_project = _validate_project(project)
        search_res = self.search(
            query=query,
            project=clean_project,
            limit=limit,
            memory_type=memory_type,
        )
        if not search_res["ok"]:
            return {
                "ok": False,
                "status": search_res.get("status", "offline"),
                "observations": [],
                "sessions": [],
                "prompts": [],
                "timeline_text": "",
                "ids": [],
                "error": search_res.get("error", "Worker unreachable."),
            }

        ids: List[int] = []
        for obs in search_res["observations"]:
            obs_id = obs.get("id")
            if isinstance(obs_id, int) and not isinstance(obs_id, bool) and obs_id > 0:
                if obs_id not in ids:
                    ids.append(obs_id)

        semantic_context = ""
        if not ids and len(query.strip()) >= MIN_SEMANTIC_QUERY_LENGTH:
            sem_res = self.semantic_search(
                query=query,
                project=clean_project,
                limit=limit,
            )
            if sem_res["ok"]:
                semantic_context = sem_res.get("context", "")
                for obs_id in sem_res.get("ids", []):
                    if obs_id not in ids:
                        ids.append(obs_id)

        timeline_text = ""
        if include_timeline and ids:
            tl_res = self.timeline(
                project=clean_project,
                anchor=ids[0],
                depth_before=depth_before,
                depth_after=depth_after,
            )
            if tl_res["ok"]:
                timeline_text = tl_res.get("text", "")

        observations: List[Dict[str, Any]] = []
        if ids:
            batch_res = self.get_observations(
                ids=ids[:limit],
                project=clean_project,
                limit=limit,
            )
            if batch_res["ok"]:
                observations = batch_res["observations"]
            else:
                observations = search_res["observations"]

        return {
            "ok": True,
            "observations": observations,
            "sessions": search_res["sessions"],
            "prompts": search_res["prompts"],
            "semantic_context": semantic_context,
            "timeline_text": timeline_text,
            "ids": ids[:limit],
        }

    def save(
        self,
        text: str,
        project: str,
        title: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        cwd: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Opt-in durable save via ``POST /api/memory/save`` with strict redaction."""
        clean_project = _validate_project(project)
        if not isinstance(text, str):
            raise ValueError("text must be a string.")
        if title is not None and not isinstance(title, str):
            raise ValueError("title must be a string when provided.")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be a dict when provided.")
        if cwd is not None and not isinstance(cwd, str):
            raise ValueError("cwd must be a string when provided.")

        redacted_text = redact_text(text).strip()
        if not redacted_text:
            return {
                "ok": True,
                "saved": False,
                "skipped": True,
                "reason": "empty_after_redaction",
            }

        payload: Dict[str, Any] = {
            "text": redacted_text,
            "project": clean_project,
        }

        if title is not None:
            redacted_title = redact_text(title).strip()
            if redacted_title:
                payload["title"] = redacted_title

        if metadata is not None:
            payload["metadata"] = redact_metadata(metadata)

        if cwd is not None and cwd.strip():
            payload["cwd"] = cwd.strip()

        res = self._request_json("POST", "/api/memory/save", body=payload)
        if not res["ok"]:
            return {
                "ok": False,
                "saved": False,
                "status": res.get("status", "offline"),
                "error": res.get("error", "Worker unreachable."),
            }

        data = res["data"]
        if isinstance(data, dict):
            return {"ok": True, "saved": True, **data}
        return {"ok": True, "saved": True, "data": data}


def get_claude_mem_tools(
    project: str,
    base_url: Optional[str] = None,
    token: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    allow_remote: bool = False,
    include_save: bool = True,
) -> List[Callable[..., Dict[str, Any]]]:
    """Build project-scoped Claude-Mem tool functions compatible with ``npcpy.tools.auto_tools``.

    Args:
        project: Required project identifier used to isolate all Claude-Mem reads and saves.
        base_url: Optional worker base URL (defaults to ``CLAUDE_MEM_URL`` or ``http://127.0.0.1:37777``).
        token: Optional worker token (defaults to ``CLAUDE_MEM_TOKEN``).
        timeout: HTTP timeout in seconds.
        allow_remote: Allow non-loopback worker URLs when explicitly requested.
        include_save: Include opt-in ``claude_mem_save`` in the returned tool list.

    Returns:
        List of Python callables ready to pass to ``NPC(tools=...)`` or ``auto_tools(...)``.
    """
    clean_project = _validate_project(project)
    client = ClaudeMemClient(
        base_url=base_url,
        token=token,
        timeout=timeout,
        allow_remote=allow_remote,
    )

    def claude_mem_search(
        query: str,
        limit: int = 10,
        memory_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Search Claude-Mem observation, session, and prompt index for the current project.

        Args:
            query: Search query text.
            limit: Maximum number of results to return.
            memory_type: Optional entry type filter.
        """
        return client.search(
            query=query,
            project=clean_project,
            limit=limit,
            memory_type=memory_type,
        )

    def claude_mem_timeline(
        anchor: Optional[int] = None,
        query: Optional[str] = None,
        depth_before: int = 3,
        depth_after: int = 3,
    ) -> Dict[str, Any]:
        """Fetch chronological Claude-Mem timeline context around an observation ID or query.

        Args:
            anchor: Observation ID to center the timeline on (mutually exclusive with query).
            query: Text query to locate the timeline anchor (mutually exclusive with anchor).
            depth_before: Number of entries before the anchor.
            depth_after: Number of entries after the anchor.
        """
        return client.timeline(
            project=clean_project,
            anchor=anchor,
            query=query,
            depth_before=depth_before,
            depth_after=depth_after,
        )

    def claude_mem_get_observations(
        ids: List[int],
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Fetch full Claude-Mem observation records for specific observation IDs.

        Args:
            ids: List of positive integer observation IDs.
            limit: Maximum number of observations to return.
        """
        return client.get_observations(
            ids=ids,
            project=clean_project,
            limit=limit,
        )

    def claude_mem_recall(
        query: str,
        limit: int = 10,
        include_timeline: bool = True,
    ) -> Dict[str, Any]:
        """Run 3-step Claude-Mem progressive disclosure recall for the current project.

        Args:
            query: Natural-language or keyword search query.
            limit: Maximum number of observations to return.
            include_timeline: Whether to include chronological timeline context.
        """
        return client.recall(
            query=query,
            project=clean_project,
            limit=limit,
            include_timeline=include_timeline,
        )

    def claude_mem_save(
        text: str,
        title: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        cwd: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Explicitly save a durable memory note to Claude-Mem after secret redaction.

        Args:
            text: Memory content to save (private tags and API keys are redacted).
            title: Optional short title for the saved memory.
            metadata: Optional structured metadata dictionary.
            cwd: Optional working directory associated with the memory.
        """
        return client.save(
            text=text,
            project=clean_project,
            title=title,
            metadata=metadata,
            cwd=cwd,
        )

    tools: List[Callable[..., Dict[str, Any]]] = [
        claude_mem_search,
        claude_mem_timeline,
        claude_mem_get_observations,
        claude_mem_recall,
    ]
    if include_save:
        tools.append(claude_mem_save)
    return tools
