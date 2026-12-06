"""Challenge 6: tools the model can call. Each tool has a Pydantic argument model (the JSON schema sent to the model is generated from it),
a description written like docs for a new teammate, and a function returning plain JSON-able data.

Failures never raise out of `ToolRegistry.execute`: they come back as {"ok": false, "error": {...}} so the model can react.
"""
from __future__ import annotations

import ast
import csv
import json
import operator
import os
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

REFERENCE_TODAY = "2026-12-04"   # the seed data is anchored to this date (see DECISIONS D3); override with DESK_TODAY


class ToolError(Exception):
    def __init__(self, type_: str, message: str, **details):
        super().__init__(message)
        self.type, self.details = type_, details


# ------------------------------------------------------------------ argument models
class GetOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(..., pattern=r"^MS-\d{5}$", description="Meridian order number, exactly like MS-10422 (MS- plus five digits).")


class CatalogFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: Optional[str] = Field(None, description="Exact category: Valves, Fittings, Fasteners, Pumps, Safety, Hazardous Goods, Electrical, Tools, Bearings or Hoses.")
    max_unit_price: Optional[float] = Field(None, description="Only products whose unit price in INR is at most this.")
    in_stock_only: bool = Field(False, description="If true, hide products with zero stock.")


class SearchCatalogArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=1, description="Words describing the product, e.g. 'brass ball valve 2in'. All words must match name, specs, SKU or category.")
    filters: Optional[CatalogFilters] = None


class CheckStockArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku: str = Field(..., pattern=r"^MS-[A-Z]{3}-\d{4}$", description="Exact catalog SKU like MS-VLV-0200. If you only have a description, call search_catalog first.")


class CalculateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: str = Field(..., min_length=1, max_length=200,
                            description="Arithmetic only: numbers, + - * / // % **, and parentheses. Write 12% of x as 0.12 * x. No variables, functions or units.")


class SearchPoliciesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=3, description="A self-contained question or keywords about Meridian policy, e.g. 'return window for opened items'.")
    as_of: Optional[str] = Field(None, description="YYYY-MM-DD. Only for questions about what the policy was on an earlier date; omit for the current policy.")


class FindOrdersArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer: Optional[str] = Field(None, description="Customer name or part of it, case-insensitive, e.g. 'Apex Industries'.")
    status: Optional[Literal["processing", "shipped", "delivered", "cancelled", "returned"]] = Field(None, description="Only orders with this status.")
    min_days_late: Optional[int] = Field(None, ge=0, description="Only orders at least this many days late (6 finds orders delayed MORE than 5 days).")
    limit: int = Field(50, ge=1, le=100, description="Maximum orders to return (default 50, max 100).")


class DraftEmailArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    to: str = Field(..., description="One recipient address: the customer's contact_email from get_order. Never an address you invented.")
    subject: str = Field(..., min_length=3, max_length=200, description="Single-line subject.")
    body: str = Field(..., min_length=20, max_length=5000, description="Plain-text email body, ready for a person to review and send.")


# ------------------------------------------------------------------ safe calculator
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
MAX_ABS = 1e18


def safe_eval(expression: str) -> float | int:
    """Evaluate arithmetic via the AST. No names, calls, attributes, subscripts or comprehensions are ever evaluated."""
    expr = expression.replace(",", "").replace("₹", "").replace("×", "*").replace("÷", "/").strip()
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ToolError("invalid_expression", f"Could not parse '{expression}': {exc.msg}. Use only numbers, operators and parentheses.")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
                raise ToolError("calculation_error", "Exponent too large (|exponent| <= 100 and |base| <= 1e6).")
            try:
                r = _BIN[type(n.op)](a, b)
            except ZeroDivisionError:
                raise ToolError("calculation_error", "Division by zero.")
            if isinstance(r, complex) or abs(r) > MAX_ABS:
                raise ToolError("calculation_error", "Result is too large or not a real number.")
            return r
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        raise ToolError("invalid_expression", f"'{expression}' contains something other than arithmetic ({type(n).__name__}).")

    r = ev(tree)
    return int(r) if isinstance(r, float) and r.is_integer() and abs(r) < 1e15 else round(r, 10) if isinstance(r, float) else r


# ------------------------------------------------------------------ registry
@dataclass
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    fn: Callable[[BaseModel], Any]

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": inline_schema(self.args)}


def inline_schema(model: type[BaseModel]) -> dict:
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def walk(n):
        if isinstance(n, dict):
            if "$ref" in n:
                return walk(dict(defs[n["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in n.items() if k not in {"title", "default"}}
        return [walk(x) for x in n] if isinstance(n, list) else n

    return walk(raw)


@dataclass
class ToolContext:
    data_dir: Path
    today: date
    retriever: Any = None          # lazily built Ch5 retriever
    log_path: Path | None = None
    outbox: Path = Path("outbox")


class ToolRegistry:
    def __init__(self, ctx: ToolContext, descriptions: dict[str, str] | None = None, agent: bool = False):
        self.ctx = ctx
        self.agent = agent
        self.tools: dict[str, Tool] = {}
        self._catalog: list[dict] | None = None
        for t in self._build() + (self._agent_tools() if agent else []):
            if descriptions and t.name in descriptions:      # stretch: experiment with worse descriptions
                t.description = descriptions[t.name]
            self.tools[t.name] = t

    # ---- public
    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def execute(self, name: str, raw_args: Any) -> dict:
        """Always returns {"ok": True, "data": ...} or {"ok": False, "error": {...}}; logs every call."""
        t0 = time.perf_counter()
        try:
            tool = self.tools.get(name)
            if tool is None:
                raise ToolError("unknown_tool", f"There is no tool called '{name}'. Available: {', '.join(self.tools)}.")
            if not isinstance(raw_args, dict):
                raise ToolError("invalid_arguments", "Tool arguments must be a JSON object.")
            try:
                args = tool.args.model_validate(raw_args)
            except ValidationError as exc:
                problems = [f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}" for e in exc.errors()]
                raise ToolError("invalid_arguments", "; ".join(problems), expected=inline_schema(tool.args)["properties"])
            result = {"ok": True, "data": tool.fn(args)}
        except ToolError as exc:
            result = {"ok": False, "error": {"type": exc.type, "message": str(exc), **exc.details}}
        except Exception as exc:  # a bug in a tool must not crash the conversation
            result = {"ok": False, "error": {"type": "tool_failure", "message": f"{type(exc).__name__}: {exc}"}}
        self._log(name, raw_args, result, (time.perf_counter() - t0) * 1000)
        return result

    def _log(self, name, args, result, ms):
        if not self.ctx.log_path:
            return
        self.ctx.log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tool": name, "args": args, "ok": result["ok"], "ms": round(ms, 2),
               "result_chars": len(json.dumps(result)), **({"error": result["error"]["type"]} if not result["ok"] else {})}
        with open(self.ctx.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    # ---- data access
    def _db(self):
        p = self.ctx.data_dir / "orders.db"
        if not p.is_file():
            raise ToolError("data_unavailable", f"Order database not found at {p}.")
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)   # read-only: Ch6 tools cannot change data
        con.row_factory = sqlite3.Row
        return con

    def catalog(self) -> list[dict]:
        if self._catalog is None:
            p = self.ctx.data_dir / "catalog.csv"
            if not p.is_file():
                raise ToolError("data_unavailable", f"Catalog not found at {p}.")
            self._catalog = [{**r, "unit_price": float(r["unit_price"]), "stock": int(r["stock"])} for r in csv.DictReader(open(p, encoding="utf-8"))]
        return self._catalog

    # ---- tool implementations
    def _late(self, o) -> int | None:
        promised = date.fromisoformat(o["promised_date"])
        if o["delivered_date"]:
            late = (date.fromisoformat(o["delivered_date"]) - promised).days
        elif o["status"] in ("shipped", "processing"):
            late = (self.ctx.today - promised).days
        else:
            return None
        return max(late, 0)

    def _get_order(self, a: GetOrderArgs):
        with self._db() as con:
            o = con.execute("SELECT o.*, c.contact_email FROM orders o JOIN customers c ON c.customer_id = o.customer_id WHERE o.id=?", (a.order_id,)).fetchone()
            if o is None:
                raise ToolError("not_found", f"No order with id {a.order_id}. Check the number with the customer; order ids look like MS-10001 to MS-10500.")
            lines = [dict(r) for r in con.execute("SELECT sku, description, qty, unit_price, line_total FROM order_lines WHERE order_id=? ORDER BY id", (a.order_id,))]
        late = self._late(o)
        return {"id": o["id"], "customer": o["customer"], "contact_email": o["contact_email"], "status": o["status"], "order_date": o["order_date"],
                "promised_date": o["promised_date"], "ship_date": o["ship_date"], "delivered_date": o["delivered_date"], "carrier": o["carrier"],
                "total_inr": o["total"], "notes": o["notes"], "days_late": late, "delayed_more_than_5_days": bool(late and late > 5),
                "days_late_as_of": self.ctx.today.isoformat(), "lines": lines}

    def _find_orders(self, a: FindOrdersArgs):
        sql, params = "SELECT id, customer, status, promised_date, delivered_date FROM orders WHERE 1=1", []
        if a.customer:
            sql += " AND lower(customer) LIKE ?"; params.append(f"%{a.customer.lower()}%")
        if a.status:
            sql += " AND status = ?"; params.append(a.status)
        with self._db() as con:
            rows = con.execute(sql + " ORDER BY id", params).fetchall()
        out = []
        for r in rows:
            late = self._late(r)
            if a.min_days_late is not None and (late is None or late < a.min_days_late):
                continue
            out.append({"id": r["id"], "customer": r["customer"], "status": r["status"], "promised_date": r["promised_date"], "days_late": late})
        return {"count": len(out), "returned": min(len(out), a.limit), "truncated": len(out) > a.limit, "days_late_as_of": self.ctx.today.isoformat(), "orders": out[:a.limit]}

    def _draft_email(self, a: DraftEmailArgs):
        import re as _re
        if not _re.fullmatch(r"[^@\s<>,;]+@[^@\s<>,;]+\.[^@\s<>,;]+", a.to):
            raise ToolError("invalid_arguments", f"'{a.to}' is not a single valid email address.")
        if "\n" in a.subject or "\r" in a.subject:
            raise ToolError("invalid_arguments", "subject must be a single line.")
        out = self.ctx.outbox
        out.mkdir(parents=True, exist_ok=True)
        n = len(list(out.glob("draft-*.txt"))) + 1
        path = out / f"draft-{n:04d}.txt"
        path.write_text(f"DRAFT - NOT SENT\nTo: {a.to}\nSubject: {a.subject}\nSaved: {time.strftime('%Y-%m-%dT%H:%M:%S')}\n\n{a.body}\n", encoding="utf-8")
        return {"draft_id": path.stem, "path": str(path), "artifact": str(path), "sent": False, "note": "Saved to the outbox for human review. Nothing was sent."}

    def _search_catalog(self, a: SearchCatalogArgs):
        words = [w for w in a.query.lower().split() if w]
        f = a.filters or CatalogFilters()
        out = []
        for r in self.catalog():
            hay = f"{r['sku']} {r['name']} {r['category']} {r['specs']}".lower()
            if all(w in hay for w in words) and (not f.category or r["category"].lower() == f.category.lower()) \
                    and (f.max_unit_price is None or r["unit_price"] <= f.max_unit_price) and (not f.in_stock_only or r["stock"] > 0):
                out.append({"sku": r["sku"], "name": r["name"], "category": r["category"], "unit_price_inr": r["unit_price"], "stock": r["stock"]})
        return {"count": len(out), "shown": min(len(out), 10), "products": out[:10],
                **({"hint": "No match. Try fewer or different words, or drop filters."} if not out else {})}

    def _check_stock(self, a: CheckStockArgs):
        for r in self.catalog():
            if r["sku"] == a.sku:
                return {"sku": r["sku"], "name": r["name"], "stock": r["stock"], "in_stock": r["stock"] > 0, "unit_price_inr": r["unit_price"]}
        raise ToolError("not_found", f"SKU {a.sku} is not in the catalog. Use search_catalog to find the right SKU.")

    def _calculate(self, a: CalculateArgs):
        return {"expression": a.expression, "result": safe_eval(a.expression)}

    def _search_policies(self, a: SearchPoliciesArgs):
        if self.ctx.retriever is None:
            from .rag import load_retriever
            self.ctx.retriever = load_retriever(self.ctx.data_dir)
        try:
            as_of = date.fromisoformat(a.as_of) if a.as_of else self.ctx.today
        except ValueError:
            raise ToolError("invalid_arguments", f"as_of '{a.as_of}' is not a YYYY-MM-DD date.")
        tr = self.ctx.retriever.search(a.query, as_of)
        notes = self.ctx.retriever.superseded_note(tr.final, as_of)
        return {"query": a.query, "as_of": as_of.isoformat(), "notes": notes,
                "passages": [{"citation": h.chunk.id, "text": " ".join(h.chunk.text.split())[:900]} for h in tr.final if not h.chunk.id.startswith("catalog.csv")]}

    def _agent_tools(self) -> list[Tool]:
        return [
            Tool("find_orders",
                 "List orders matching filters: customer name (partial, case-insensitive), status, and minimum days late. Returns order ids with status, promised date and days_late "
                 "(no line items; call get_order for those). Use it to discover which orders to look at, e.g. customer='Apex Industries' with min_days_late=6 finds orders delayed "
                 "MORE than 5 days. Results are capped by `limit`; check `truncated`.",
                 FindOrdersArgs, self._find_orders),
            Tool("draft_email",
                 "Save a DRAFT email to the outbox folder for a human to review. It never sends anything. Use the customer's contact_email from get_order as `to`, "
                 "quote the order id, promised date and the policy clause you were given by search_policies (with its citation id). One call = one draft.",
                 DraftEmailArgs, self._draft_email),
        ]

    def _build(self) -> list[Tool]:
        return [
            Tool("get_order",
                 "Look up ONE Meridian order by its order number and return its live status from the order database: customer, status "
                 "(processing/shipped/delivered/cancelled/returned), order, promised, ship and delivered dates, carrier, total in INR, notes, every line item with "
                 "SKU, quantity and the unit price charged, plus days_late and delayed_more_than_5_days. Use this for any question about a specific order. "
                 "It cannot list or search orders; you need the exact order id. Returns a not_found error for unknown ids.",
                 GetOrderArgs, self._get_order),
            Tool("search_catalog",
                 "Search the product catalog by words (name, specs, SKU, category) and optional filters. Returns up to 10 products with SKU, name, category, "
                 "unit price in INR and stock. Use it to turn a customer's description such as '2-inch brass valve' into real SKUs and to compare prices. "
                 "Never invent a SKU: if this returns nothing, say the product was not found.",
                 SearchCatalogArgs, self._search_catalog),
            Tool("check_stock",
                 "Get current stock level and unit price for ONE exact SKU. Use it when the question is whether an item is available or how many are on hand. "
                 "Needs a real SKU; use search_catalog first if you only have a description.",
                 CheckStockArgs, self._check_stock),
            Tool("calculate",
                 "Evaluate an arithmetic expression exactly. ALWAYS use this for any totals, discounts, percentages, taxes or unit conversions instead of computing "
                 "in your head. Supports numbers, + - * / // % ** and parentheses only; write 12% of x as 0.12 * x. Returns the numeric result.",
                 CalculateArgs, self._calculate),
            Tool("search_policies",
                 "Search Meridian's policy documents (returns, warranty, shipping, hazardous goods, bulk pricing, credit terms, refunds and approval limits, "
                 "cancellation, delay compensation, damaged goods, privacy, substitution). Returns the most relevant passages, each with a citation id like "
                 "returns-update-2026.md#2, and notes when one policy supersedes another. Quote policy only from these passages and cite the id.",
                 SearchPoliciesArgs, self._search_policies),
        ]


def default_registry(data_dir: str | Path | None = None, log_path: str | Path | None = None, descriptions: dict[str, str] | None = None,
                     agent: bool = False, outbox: str | Path | None = None) -> ToolRegistry:
    d = Path(data_dir or os.environ.get("DESK_DATA_DIR", "data"))
    today = date.fromisoformat(os.environ.get("DESK_TODAY", REFERENCE_TODAY))
    lp = Path(log_path) if log_path else Path(os.environ.get("DESK_TOOL_LOG", ".desk/tool_calls.jsonl"))
    ob = Path(outbox or os.environ.get("DESK_OUTBOX", "outbox"))
    return ToolRegistry(ToolContext(d, today, log_path=lp, outbox=ob), descriptions, agent)
