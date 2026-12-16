"""LLM clients. OllamaClient uses Ollama's native /api/chat endpoint, which reports token counts."""
import json
import socket
import time
import urllib.error
import urllib.request


class LLMUnavailable(Exception):
    """The server cannot be reached at all (stops the experiment so it can be resumed)."""


class LLMNoResponse(Exception):
    """The server is up but repeatedly failed to answer this request (the call is skipped)."""


class OllamaClient:
    def __init__(self, host, model, temperature=0.8, num_ctx=32768, request_timeout_s=900,
                 keep_alive=-1, max_output_tokens=6144, timeout_retries=3, **_):
        self.url = host.rstrip("/") + "/api/chat"
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout = request_timeout_s
        self.keep_alive = keep_alive
        self.max_output_tokens = max_output_tokens
        self.timeout_retries = timeout_retries

    def _body(self, messages, seed):
        options = {"temperature": self.temperature, "num_ctx": self.num_ctx,
                   "num_predict": self.max_output_tokens}
        if seed is not None:
            options["seed"] = int(seed)
        return json.dumps({"model": self.model, "messages": messages, "stream": False,
                           "keep_alive": self.keep_alive, "options": options}).encode("utf-8")

    def chat(self, messages, seed=None):
        delay, timeouts, down = 10, 0, 0
        while True:
            # A timed-out request is retried with a different seed, because the same seed
            # reproduces the same (runaway) generation.
            s = None if seed is None else seed + 7919 * timeouts
            try:
                req = urllib.request.Request(self.url, data=self._body(messages, s),
                                             headers={"Content-Type": "application/json"})
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["message"]["content"], {
                    "prompt_tokens": data.get("prompt_eval_count", 0),
                    "completion_tokens": data.get("eval_count", 0),
                    "seconds": time.time() - t0,
                    "truncated": data.get("done_reason") == "length",
                    "retries": timeouts,
                }
            except (TimeoutError, socket.timeout) as e:
                timeouts += 1
                print(f"[llm] request timed out ({e}); attempt {timeouts} of {self.timeout_retries}", flush=True)
                if timeouts >= self.timeout_retries:
                    raise LLMNoResponse(f"No response after {timeouts} timed-out attempts.")
            except urllib.error.URLError as e:
                if isinstance(getattr(e, "reason", None), (TimeoutError, socket.timeout)):
                    timeouts += 1
                    print(f"[llm] request timed out; attempt {timeouts} of {self.timeout_retries}", flush=True)
                    if timeouts >= self.timeout_retries:
                        raise LLMNoResponse(f"No response after {timeouts} timed-out attempts.")
                    continue
                down += 1
                print(f"[llm] server unreachable ({e}); retrying in {delay} s", flush=True)
                if down >= 40:
                    raise LLMUnavailable("The Ollama server could not be reached for about one hour.")
                time.sleep(delay)
                delay = min(delay * 2, 120)
            except (ConnectionError, json.JSONDecodeError, KeyError) as e:
                down += 1
                print(f"[llm] bad or missing response ({e}); retrying in {delay} s", flush=True)
                if down >= 40:
                    raise LLMUnavailable("The Ollama server did not respond correctly for about one hour.")
                time.sleep(delay)
                delay = min(delay * 2, 120)


def make_client(cfg):
    if cfg.get("backend") == "mock":
        from .mock_llm import MockClient
        return MockClient(**cfg)
    return OllamaClient(**cfg)
