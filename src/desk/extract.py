"""Challenge 3: email -> validated OrderRequest, with a repair loop and a needs_review pile."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from pydantic import ValidationError

from .config import Settings
from .llm import DeskError, create_with_retry, estimate_cost, make_backend
from .schema import OrderRequest, provider_json_schema

MAX_REPAIRS = 2

EXTRACT_SYSTEM = """\
You extract structured data from customer emails sent to Meridian Supply Co. (B2B industrial supplies).
Return ONLY a JSON object matching the schema. Rules:
- intent: the PRIMARY request (first request in the email, or the clearly dominant one): order | status | complaint | return | other.
  secondary_intents: every other distinct intent in the same email (never repeat the primary). Cancellations and policy or stock questions are `other`.
- line_items: one entry per product mentioned, each tagged with for_intent (the primary or a secondary intent). quantity is the number as written
  (3 dozen -> quantity 3, unit "dozen"). Do NOT invent quantities; omit a product whose quantity is not stated.
- sku: ONLY if a catalog SKU such as MS-VLV-0200 is literally written in the email. If the customer describes a product in words, set sku to null and put the
  words in description. Never guess or construct a SKU.
- order_ids: existing order numbers like MS-10422 that the email mentions.
- requested_date: YYYY-MM-DD only when the email states a specific date (resolve "20 Nov" using the email's Date header year); vague phrases such as "next week" -> null.
- urgency: low (no time pressure) | normal (default) | high (explicit urgency word or a deadline within about a week) | critical (production stopped or safety risk).
- customer: the organisation named in the body or signature; otherwise the sender's name.
- confidence: 0 to 1, how sure you are of the whole extraction."""


@dataclass
class ExtractResult:
    file: str
    status: str                      # "valid" | "needs_review"
    request: OrderRequest | None
    attempts: int = 0                # model calls made (1 + repairs used)
    errors: list[str] = field(default_factory=list)   # validation error text from the LAST failed attempt
    last_raw: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    error_history: list[list[str]] = field(default_factory=list)

    def to_record(self) -> dict:
        r = {"file": self.file, "status": self.status, "attempts": self.attempts, "repairs": max(0, self.attempts - 1),
             "input_tokens": self.input_tokens, "output_tokens": self.output_tokens, "cost_usd": round(self.cost_usd, 6),
             "request": self.request.model_dump() if self.request else None}
        if self.status != "valid":
            r["errors"], r["last_raw"] = self.errors, self.last_raw[:2000]
        if self.error_history:
            r["error_history"] = self.error_history
        return r


def _format_errors(exc: Exception) -> list[str]:
    if isinstance(exc, ValidationError):
        return [f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}" for e in exc.errors()]
    return [str(exc)]


def parse_and_validate(raw: str) -> OrderRequest:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"output is not valid JSON ({exc.msg} at char {exc.pos}); return ONLY the JSON object, with no commentary") from exc
    if not isinstance(data, dict):
        raise ValueError("output must be a JSON object")
    return OrderRequest.model_validate(data)


def extract_email(text: str, name: str, settings: Settings, *, backend=None, model: str | None = None,
                  sleep: Callable[[float], None] = time.sleep) -> ExtractResult:
    backend = backend or make_backend(settings)
    model = model or settings.model
    messages = [{"role": "user", "content": text}]
    res = ExtractResult(file=name, status="needs_review", request=None)
    schema = provider_json_schema()
    for attempt in range(1, MAX_REPAIRS + 2):
        params = dict(model=model, max_tokens=1500, system=EXTRACT_SYSTEM, messages=list(messages),
                      output_config={"format": {"type": "json_schema", "schema": schema}})
        resp, _, _ = create_with_retry(backend, params, settings, sleep)
        raw = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        res.attempts = attempt
        res.input_tokens += resp.usage.input_tokens
        res.output_tokens += resp.usage.output_tokens
        res.cost_usd += estimate_cost(settings, resp.usage.input_tokens, resp.usage.output_tokens)
        res.last_raw = raw
        try:
            res.request, res.status, res.errors = parse_and_validate(raw), "valid", []
            return res
        except (ValidationError, ValueError) as exc:
            res.errors = _format_errors(exc)
            res.error_history.append(res.errors)
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": "Your previous output was invalid:\n- " + "\n- ".join(res.errors) +
                          "\nReturn the corrected JSON object only."}]
    return res  # needs_review after MAX_REPAIRS repairs


def run_batch(email_dir: Path, results_path: Path, review_path: Path, settings: Settings, *, backend=None, model: str | None = None,
              sleep=time.sleep, progress: Callable[[str], None] = lambda s: None) -> list[ExtractResult]:
    backend = backend or make_backend(settings)
    files = sorted(Path(email_dir).glob("*.txt"))
    if not files:
        raise DeskError(f"No .txt emails found in {email_dir}")
    results = []
    for f in files:
        try:
            r = extract_email(f.read_text(encoding="utf-8"), f.name, settings, backend=backend, model=model, sleep=sleep)
        except DeskError as exc:  # provider outage etc.: record, keep going, never crash the batch
            r = ExtractResult(file=f.name, status="needs_review", request=None, errors=[f"provider error: {exc}"])
        results.append(r)
        progress(f"{f.name}: {r.status} (attempts {r.attempts})")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text("".join(json.dumps(r.to_record()) + "\n" for r in results), encoding="utf-8")
    review_path.write_text("".join(json.dumps(r.to_record()) + "\n" for r in results if r.status != "valid"), encoding="utf-8")
    return results
