"""Small stdlib-only OpenAI-compatible chat transport."""
import json
import math
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("redirects refused")


class OpenAICompatClient:
    """HTTPS remote by default; allow_http_remote preserves the old LAN teacher.

    Dialogue CLI never enables that compatibility switch. No hidden retries or
    provider fallback. A token cap of None is only for legacy request parity.
    """
    def __init__(self, base_url, model, api_key=None, timeout_s=30., *, allow_http_remote=False):
        if not isinstance(base_url, str) or not isinstance(model, str) or not model:
            raise ValueError("invalid endpoint or model")
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("invalid timeout")
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("explicit HTTP(S) endpoint required")
        if parsed.scheme == "http" and parsed.hostname not in ("127.0.0.1", "localhost", "::1") and not allow_http_remote:
            raise ValueError("HTTP is limited to loopback")
        path = parsed.path.rstrip("/")
        if path.endswith("/chat/completions"):
            endpoint = path
        elif path.endswith("/v1"):
            endpoint = path + "/chat/completions"
        else:
            endpoint = path + "/v1/chat/completions"
        self.url = urlunsplit((parsed.scheme, parsed.netloc, endpoint, "", ""))
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.opener = build_opener(_NoRedirect())

    def request(self, messages, *, temperature=0, max_tokens=512):
        if not isinstance(messages, list) or not messages or any(not isinstance(m, dict) for m in messages):
            raise ValueError("messages must be a non-empty list of objects")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("invalid temperature")
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1 or max_tokens > 1_000_000):
            raise ValueError("invalid max_tokens")
        payload={"model": self.model, "temperature": temperature, "messages": messages}
        if max_tokens is not None:payload['max_tokens']=max_tokens
        body = json.dumps(payload, ensure_ascii=False).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + str(self.api_key)
        try:
            with self.opener.open(Request(self.url, data=body, headers=headers, method="POST"), timeout=self.timeout_s) as response:
                raw = response.read(4 * 1024 * 1024 + 1)
        except ValueError as exc:
            if str(exc) == "redirects refused":
                raise ValueError("LLM redirects refused") from None
            raise ValueError("LLM transport request failed") from None
        except Exception as exc:
            raise ValueError("LLM transport request failed") from None
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError("LLM response too large")
        try:
            payload = json.loads(raw)
            message = payload["choices"][0]["message"]
            if not isinstance(message, dict):
                raise ValueError
        except (ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid LLM response envelope") from None
        usage = payload.get("usage")
        if usage is not None:
            if not isinstance(usage, dict):
                raise ValueError("invalid LLM usage")
            usage = {k: v for k, v in usage.items() if k in ("prompt_tokens", "completion_tokens", "total_tokens")}
            if any(type(v) is not int or v < 0 for v in usage.values()):
                raise ValueError("invalid LLM usage")
        return {"content": message.get("content"), "reasoning_content": message.get("reasoning_content"), "usage": usage}
