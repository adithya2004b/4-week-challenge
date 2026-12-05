"""Challenge 3: field-level accuracy against hand labels, and the SKU-exists check."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ["customer", "intent", "secondary_intents", "order_ids", "line_items", "requested_date", "urgency"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _norm(s):
    return " ".join(str(s).lower().split()) if s is not None else None


def _line_keys(lines: list[dict], labelled: list[dict] | None = None):
    """Multiset keys: (sku, qty) when a SKU is present, else ('', qty). Description text is not compared (free text)."""
    return Counter((li.get("sku") or "", li["quantity"]) for li in lines)


def compare(pred: dict, label: dict) -> dict[str, bool]:
    ok = {
        "customer": _norm(pred.get("customer")) == _norm(label["customer"]),
        "intent": pred["intent"] == label["intent"],
        "secondary_intents": set(pred["secondary_intents"]) == set(label["secondary_intents"]),
        "order_ids": set(pred["order_ids"]) == set(label["order_ids"]),
        "requested_date": pred.get("requested_date") == label["requested_date"],
        "urgency": pred["urgency"] == label["urgency"],
    }
    # Line items: a label line WITHOUT a sku matches on quantity alone (whatever SKU the model filled is judged by check_skus).
    pl, ll = list(pred["line_items"]), list(label["line_items"])
    unmatched = list(pl)
    good = True
    for li in ll:
        hit = next((p for p in unmatched if p["quantity"] == li["quantity"] and (not li.get("sku") or p.get("sku") == li["sku"])), None)
        if hit is None:
            good = False
        else:
            unmatched.remove(hit)
    ok["line_items"] = good and not unmatched
    return ok


def accuracy_report(results_path: Path, labels_path: Path) -> tuple[str, dict]:
    results = {r["file"]: r for r in load_jsonl(results_path)}
    labels = load_jsonl(labels_path)
    per_field = defaultdict(lambda: [0, 0])
    n_valid = sum(1 for r in results.values() if r["status"] == "valid")
    missing, review = [], []
    for lab in labels:
        r = results.get(lab["file"])
        if r is None:
            missing.append(lab["file"]); continue
        if r["status"] != "valid":
            review.append(lab["file"])
            for f in FIELDS: per_field[f][1] += 1   # a needs_review email counts as wrong on every field
            continue
        for f, good in compare(r["request"], lab).items():
            per_field[f][0] += good
            per_field[f][1] += 1
    lines = [f"Extraction accuracy on {len(labels)} hand-labelled emails ({len(labels) - len(missing)} had results)",
             f"All emails: {len(results)} | valid: {n_valid} | needs_review: {len(results) - n_valid}",
             "", f"{'field':<20}{'correct':>8}{'of':>5}{'accuracy':>10}"]
    tot_ok = tot_n = 0
    for f in FIELDS:
        c, n = per_field[f]
        lines.append(f"{f:<20}{c:>8}{n:>5}{(c / n if n else 0):>10.0%}")
        tot_ok += c; tot_n += n
    lines.append(f"{'ALL FIELDS':<20}{tot_ok:>8}{tot_n:>5}{(tot_ok / tot_n if tot_n else 0):>10.0%}")
    if review: lines.append(f"\nLabelled emails in needs_review (scored wrong): {', '.join(review)}")
    if missing: lines.append(f"Labelled emails with no result: {', '.join(missing)}")
    return "\n".join(lines), {f: per_field[f] for f in FIELDS}


def check_skus(results_path: Path, catalog_path: Path) -> tuple[str, int, int]:
    """Count SKUs in valid results that are not in catalog.csv (hallucinated or mistyped)."""
    cat = {r["sku"] for r in csv.DictReader(open(catalog_path, encoding="utf-8"))}
    total = bad = 0
    rows = []
    for r in load_jsonl(results_path):
        if r["status"] != "valid":
            continue
        for li in r["request"]["line_items"]:
            if li.get("sku"):
                total += 1
                if li["sku"] not in cat:
                    bad += 1
                    rows.append(f"  {r['file']}: {li['sku']} (qty {li['quantity']}) not in catalog")
    return "\n".join([f"SKUs filled in: {total} | not in catalog.csv: {bad}", *rows]), total, bad
