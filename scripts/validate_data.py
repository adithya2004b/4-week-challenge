#!/usr/bin/env python3
"""Validate the synthetic datasets against the spec. Exit code 1 on any failure."""
from __future__ import annotations

import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def main() -> int:
    rows = list(csv.DictReader(open(DATA / "catalog.csv", encoding="utf-8")))
    skus = {r["sku"]: r for r in rows}
    check("catalog ~200 products", 190 <= len(rows) <= 215, f"{len(rows)} rows")
    check("catalog SKUs unique", len(skus) == len(rows))
    check("SKU format MS-XXX-0000", all(re.fullmatch(r"MS-[A-Z]{3}-\d{4}", s) for s in skus))
    check("MS-VLV-0200 exists", "MS-VLV-0200" in skus, skus.get("MS-VLV-0200", {}).get("name", ""))
    check("catalog has out-of-stock items", any(int(r["stock"]) == 0 for r in rows))

    con = sqlite3.connect(DATA / "orders.db")
    n_orders = con.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    check("orders ~500", n_orders == 500, str(n_orders))
    check("order id format", all(re.fullmatch(r"MS-\d{5}", i) for (i,) in con.execute("SELECT id FROM orders")))
    check("MS-10422 exists", con.execute("SELECT COUNT(*) FROM orders WHERE id='MS-10422'").fetchone()[0] == 1)
    bad_totals = con.execute("SELECT COUNT(*) FROM orders o WHERE ABS(o.total - (SELECT SUM(line_total) FROM order_lines l WHERE l.order_id=o.id)) > 0.001").fetchone()[0]
    check("order totals equal sum of lines", bad_totals == 0, f"{bad_totals} bad")
    unknown = con.execute("SELECT COUNT(*) FROM order_lines").fetchone()[0]
    orphan = [s for (s,) in con.execute("SELECT DISTINCT sku FROM order_lines") if s not in skus]
    check("every order line SKU is in catalog", not orphan, f"{unknown} lines")

    mism = []
    for oid, sku, up in con.execute("SELECT order_id, sku, unit_price FROM order_lines"):
        if abs(float(skus[sku]["unit_price"]) - up) > 0.001:
            mism.append((oid, sku))
    check("exactly 10 pricing mismatches in DB", len(mism) == 10, f"found {len(mism)}")
    key = json.loads((DATA / "PLANTED_MISMATCHES.json").read_text(encoding="utf-8"))
    check("answer key matches DB mismatches", sorted((m["order_id"], m["sku"]) for m in key["mismatches"]) == sorted(mism))

    apex = con.execute(
        "SELECT COUNT(*) FROM orders WHERE customer='Apex Industries' AND ((delivered_date IS NOT NULL AND julianday(delivered_date)-julianday(promised_date)>5)"
        " OR (status='shipped' AND julianday('2026-12-04')-julianday(promised_date)>5))").fetchone()[0]
    check("Apex has >=6 orders delayed >5 days", apex >= 6, str(apex))

    pols = sorted((DATA / "policies").glob("*.md"))
    check("10-15 policy documents", 10 <= len(pols) <= 15, f"{len(pols)}")
    table_docs = [p.name for p in pols if re.search(r"^\|[-| ]+\|$", p.read_text(encoding="utf-8"), re.M)]
    check("at least two policies contain tables", len(table_docs) >= 2, ", ".join(table_docs))
    fm = {}
    for p in pols:
        m = re.match(r"---\n(.*?)\n---", p.read_text(encoding="utf-8"), re.S)
        fm[p.name] = dict(l.split(": ", 1) for l in m.group(1).splitlines()) if m else {}
    check("all policies have effective_date", all("effective_date" in v for v in fm.values()))
    a, b = fm["returns.md"], fm["returns-update-2026.md"]
    t_a, t_b = (DATA / "policies/returns.md").read_text(), (DATA / "policies/returns-update-2026.md").read_text()
    check("contradictory pair with different effective dates",
          a["effective_date"] != b["effective_date"] and "within 14 days" in t_a and "within 7 days" in t_b,
          f"{a['effective_date']} (14d) vs {b['effective_date']} (7d)")

    emails = sorted((DATA / "emails").glob("*.txt"))
    check("exactly 30 emails", len(emails) == 30, str(len(emails)))
    check("emails have From/Date/Subject headers", all(re.match(r"From: .+\nDate: .+\nSubject: .+\n\n", e.read_text(encoding="utf-8")) for e in emails))

    print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
