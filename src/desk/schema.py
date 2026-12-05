"""Challenge 3: the OrderRequest schema.

Multi-intent rule (explicit, and enforced by validation):
  * `intent` is the PRIMARY intent: the first request in the email, or the most important one if it is obviously a different one.
  * `secondary_intents` lists every other distinct intent present (never repeats the primary, no duplicates).
  * Every line item says which intent it belongs to via `for_intent`, which must be the primary or a secondary intent.
  * Cancellations and policy/stock questions that fit no other intent are `other`.
"""
from __future__ import annotations

import copy
import re
from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Intent = Literal["order", "status", "complaint", "return", "other"]
Urgency = Literal["low", "normal", "high", "critical"]
SKU_RE = re.compile(r"^MS-[A-Z]{3}-\d{4}$")
ORDER_ID_RE = re.compile(r"^MS-\d{5}$")


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku: Optional[str] = Field(None, description="Only if a catalog SKU like MS-VLV-0200 is written in the email; otherwise null. Never guess.")
    description: Optional[str] = Field(None, description="The product as the customer described it, if no SKU was given.")
    quantity: int = Field(..., description="Positive whole number exactly as stated (3 dozen -> 3 with unit 'dozen').")
    unit: Optional[str] = Field(None, description="Unit word as written (pack, box, dozen, roll, m, pair) or null.")
    for_intent: Intent = Field(..., description="Which of the email's intents this line belongs to.")

    @field_validator("sku")
    @classmethod
    def _sku(cls, v):
        if v is not None and not SKU_RE.match(v):
            raise ValueError(f"sku '{v}' is not in the form MS-XXX-0000; use null if no SKU is written in the email")
        return v

    @field_validator("quantity")
    @classmethod
    def _qty(cls, v):
        if v <= 0:
            raise ValueError("quantity must be a positive whole number")
        return v

    @model_validator(mode="after")
    def _needs_identity(self):
        if not self.sku and not (self.description and self.description.strip()):
            raise ValueError("a line item needs a sku or a description")
        return self


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer: Optional[str] = Field(None, description="Organisation named in the email or signature; else the sender's name; else null.")
    intent: Intent = Field(..., description="Primary intent (see module docs).")
    secondary_intents: list[Intent] = Field(default_factory=list, description="Other distinct intents in the same email.")
    order_ids: list[str] = Field(default_factory=list, description="Existing order IDs mentioned, like MS-10422.")
    line_items: list[LineItem] = Field(default_factory=list)
    requested_date: Optional[str] = Field(None, description="Delivery/response date as YYYY-MM-DD when the email gives one; vague ('next week') -> null.")
    urgency: Urgency = Field(..., description="low / normal / high / critical (see instructions).")
    confidence: float = Field(..., description="Your confidence in this extraction, 0 to 1.")

    @field_validator("order_ids")
    @classmethod
    def _oids(cls, v):
        bad = [x for x in v if not ORDER_ID_RE.match(x)]
        if bad:
            raise ValueError(f"order_ids must look like MS-10422, got {bad}")
        return v

    @field_validator("requested_date")
    @classmethod
    def _date(cls, v):
        if v is not None:
            try:
                date.fromisoformat(v)
            except ValueError:
                raise ValueError(f"requested_date '{v}' is not a valid YYYY-MM-DD date; use null if the email gives no exact date")
        return v

    @field_validator("confidence")
    @classmethod
    def _conf(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        return v

    @model_validator(mode="after")
    def _multi_intent_rules(self):
        if self.intent in self.secondary_intents:
            raise ValueError("secondary_intents must not repeat the primary intent")
        if len(set(self.secondary_intents)) != len(self.secondary_intents):
            raise ValueError("secondary_intents must not contain duplicates")
        allowed = {self.intent, *self.secondary_intents}
        for i, li in enumerate(self.line_items):
            if li.for_intent not in allowed:
                raise ValueError(f"line_items[{i}].for_intent '{li.for_intent}' is not the primary or a secondary intent")
        if self.intent == "order" and not any(li.for_intent == "order" for li in self.line_items):
            raise ValueError("intent is 'order' but no line item has for_intent 'order'")
        return self


def provider_json_schema() -> dict:
    """JSON Schema for the provider's structured-output mode.

    Provider schema modes support only a subset of JSON Schema, so $refs are inlined, objects are closed
    (additionalProperties: false) and value constraints are dropped. Those constraints are enforced by the
    Pydantic validators above, which is what the repair loop relies on.
    """
    raw = OrderRequest.model_json_schema()
    defs = raw.pop("$defs", {})

    def clean(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return clean(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            out = {k: clean(v) for k, v in node.items() if k not in {"title", "default", "minimum", "maximum", "minLength", "maxLength", "pattern", "format"}}
            if out.get("type") == "object":
                out["additionalProperties"] = False
                out["required"] = list(out.get("properties", {}))
            return out
        if isinstance(node, list):
            return [clean(x) for x in node]
        return node

    return clean(raw)
