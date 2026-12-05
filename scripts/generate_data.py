#!/usr/bin/env python3
"""Deterministic synthetic seed data for Meridian Supply Co. (Desk).

Produces, under ``data/``:
  catalog.csv              ~200 products
  orders.db                SQLite, 500 orders (+ order_lines, customers)
  PLANTED_MISMATCHES.json  the 10 deliberately wrong line prices (answer key for Challenge 12)
  policies/*.md            13 policy documents (tables + one contradictory pair)
  emails/*.txt             30 customer emails

Everything is generated from SEED; running twice yields identical content.
No LLM or network is used. Run:  python scripts/generate_data.py
"""
from __future__ import annotations

import csv
import itertools
import json
import random
import shutil
import sqlite3
from datetime import date, timedelta
from pathlib import Path

SEED = 20260604
REFERENCE_DATE = date(2026, 12, 4)  # "today" for status/delay logic, so output is reproducible
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

rng = random.Random(SEED)


def r5(x: float) -> int:
    """Round a rupee price to the nearest 5."""
    return max(5, int(round(x / 5.0)) * 5)


# --------------------------------------------------------------------------- catalog
def build_catalog() -> list[dict]:
    products: list[dict] = []

    def add(code: str, rows: list[tuple[str, str, int]], start: int = 100, step: int = 10) -> None:
        for i, (name, specs, price) in enumerate(rows):
            products.append(
                {
                    "sku": f"MS-{code}-{start + i * step:04d}",
                    "name": name,
                    "category": CATS[code],
                    "unit_price": price,
                    "stock": rng.choice([0, 0, 15, 40, 85, 120, 240, 400, 650]) if rng.random() < 0.9 else rng.randint(1, 900),
                    "specs": specs,
                }
            )

    CATS = {
        "VLV": "Valves", "FIT": "Fittings", "FAS": "Fasteners", "PMP": "Pumps", "SAF": "Safety",
        "HAZ": "Hazardous Goods", "ELC": "Electrical", "TLS": "Tools", "BRG": "Bearings", "HOS": "Hoses",
    }

    # Valves: forced entries so Challenge-1/3/4 break-it cases exist (MS-VLV-0200 = 2in brass ball valve).
    vtypes = {"Ball": 900, "Gate": 1100, "Globe": 1300, "Check": 800, "Butterfly": 2200, "Needle": 1500}
    vmats = {"Brass": 1.0, "Stainless Steel 304": 2.1, "PVC": 0.45, "Cast Iron": 1.4}
    vsizes = {0.5: 0.35, 1: 0.6, 2: 1.0, 3: 1.9, 4: 2.8}
    combos = list(itertools.product(vtypes, vmats, vsizes))
    forced = [("Ball", "Brass", 2), ("Gate", "Brass", 2), ("Ball", "Brass", 1), ("Ball", "Stainless Steel 304", 2)]
    rest = [c for c in combos if c not in forced]
    chosen = forced + rng.sample(rest, 24)
    chosen.remove(("Ball", "Brass", 2))
    chosen.insert(10, ("Ball", "Brass", 2))  # position 10 => number 0100 + 10*10 = 0200
    rows = []
    for t, m, s in chosen:
        price = 1875 if (t, m, s) == ("Ball", "Brass", 2) else r5(vtypes[t] * vmats[m] * vsizes[s])
        size_txt = f"{s:g}in"
        rows.append((f"{m} {t} Valve {size_txt}", f"material={m}; type={t}; size={size_txt}; connection=BSP threaded; PN16", price))
    add("VLV", rows)

    # Fittings
    ftypes = {"Elbow 90deg": 90, "Elbow 45deg": 85, "Tee": 140, "Coupling": 60, "Reducer": 95, "Union": 210, "Nipple": 45, "End Cap": 40, "Flange": 260}
    fmats = {"Brass": 1.0, "Stainless Steel 316": 2.3, "Galvanized Steel": 0.7, "PVC": 0.35}
    fsizes = {0.5: 0.5, 1: 1.0, 2: 2.2, 3: 3.6}
    fc = rng.sample(list(itertools.product(ftypes, fmats, fsizes)), 28)
    add("FIT", [(f"{m} {t} {s:g}in", f"material={m}; size={s:g}in; thread=BSP", r5(ftypes[t] * fmats[m] * fsizes[s])) for t, m, s in fc], 100, 10)

    # Fasteners (pack of 100)
    fa_types = {"Hex Bolt": 420, "Socket Cap Screw": 560, "Hex Nut": 260, "Flat Washer": 140, "Self-Tapping Screw": 380, "Anchor Bolt": 880, "Threaded Stud": 640}
    fa_sizes = {"M6": 0.7, "M8": 1.0, "M10": 1.5, "M12": 2.2, "M16": 3.8}
    fa_fin = {"Zinc Plated": 1.0, "Stainless A2": 2.4}
    fa = rng.sample(list(itertools.product(fa_types, fa_sizes, fa_fin)), 30)
    add("FAS", [(f"{t} {s} {f} (pack of 100)", f"size={s}; finish={f}; pack=100", r5(fa_types[t] * fa_sizes[s] * fa_fin[f])) for t, s, f in fa], 100, 10)

    # Pumps
    pt = {"Centrifugal": 9800, "Gear": 14500, "Diaphragm": 17800, "Submersible": 12600, "Booster": 21000}
    pk = {0.37: 0.7, 0.75: 1.0, 1.5: 1.7, 2.2: 2.4, 3.7: 3.6}
    pp = rng.sample(list(itertools.product(pt, pk)), 16)
    add("PMP", [(f"{t} Pump {k}kW", f"power={k}kW; type={t}; voltage=415V 3-phase", r5(pt[t] * pk[k])) for t, k in pp], 100, 10)

    # Safety
    sa = [("Safety Helmet", ["Standard", "Heavy Duty"], 380), ("Nitrile Gloves", ["Size M", "Size L", "Size XL"], 240),
          ("Safety Goggles", ["Clear", "Tinted"], 210), ("Ear Muffs", ["SNR 27", "SNR 31"], 460), ("Hi-Vis Vest", ["Class 2", "Class 3"], 290),
          ("Steel Toe Boots", ["UK 8", "UK 9", "UK 10"], 2150), ("Half-Face Respirator", ["P2", "A1P2"], 1350),
          ("Full Body Harness", ["Standard", "Dual Lanyard"], 3200), ("Face Shield", ["Standard"], 330)]
    srows = [(f"{n} {v}", f"variant={v}; standard=IS/EN certified", p + 10 * i) for n, vs, p in sa for i, v in enumerate(vs)]
    add("SAF", srows[:22], 100, 10)

    # Hazardous goods
    hz = [("Industrial Solvent 20L", 4200), ("Acetylene Cylinder 7kg", 5600), ("Compressed Nitrogen Cylinder 47L", 2900), ("Sulphuric Acid 5L", 1450),
          ("Caustic Soda Flakes 25kg", 2650), ("Lithium Battery Pack 48V", 18400), ("Paint Thinner 20L", 3100), ("Degreaser Concentrate 20L", 3650),
          ("Propane Cylinder 19kg", 3300), ("Hydraulic Oil ISO 68 20L", 4800), ("Hydrochloric Acid 5L", 1250), ("Epoxy Resin Kit 4kg", 2200),
          ("Aerosol Lubricant (case of 12)", 2700), ("Calcium Hypochlorite 45kg", 6900)]
    add("HAZ", [(n, "class=DG regulated; ship by approved carrier only; see hazardous-goods policy", p) for n, p in hz], 100, 10)

    # Electrical
    el = [("PVC Copper Cable 2.5mm2 100m", 5900), ("PVC Copper Cable 4mm2 100m", 8900), ("MCB 16A Single Pole", 310), ("MCB 32A Double Pole", 640),
          ("Contactor 25A 3-pole", 1850), ("Contactor 40A 3-pole", 2950), ("Thermal Overload Relay 12-18A", 1450), ("Terminal Block 10mm2 (pack of 50)", 780),
          ("DOL Motor Starter 5HP", 4100), ("LED Floodlight 100W", 1650), ("LED Floodlight 200W", 2950), ("Isolator Switch 63A", 1250),
          ("Industrial Socket 32A IP67", 890), ("Cable Gland M20 (pack of 20)", 540), ("Cable Tray 2m Galvanized", 1180), ("Push Button Station", 420),
          ("Proximity Sensor M18 NPN", 960), ("Digital Panel Meter", 1320), ("Control Transformer 100VA", 2150), ("VFD 1.5kW", 9800)]
    add("ELC", [(n, "rating as per name; IS certified", p) for n, p in el], 100, 10)

    # Tools
    tl = [("Combination Spanner Set 8-24mm", 2450), ("Adjustable Wrench 12in", 890), ("Pipe Wrench 18in", 1650), ("Torque Wrench 40-200Nm", 6900),
          ("Digital Vernier Caliper 150mm", 1850), ("Cordless Drill 18V", 7800), ("Angle Grinder 4in", 3400), ("Hacksaw Frame", 380),
          ("Bench Vice 150mm", 4200), ("Socket Set 1/2in 32pc", 5200), ("Allen Key Set Metric", 540), ("Measuring Tape 8m", 260),
          ("Rubber Mallet 500g", 330), ("Pipe Cutter 1-2in", 1450), ("Soldering Iron 60W", 720), ("Spirit Level 600mm", 690),
          ("Hydraulic Jack 5T", 3900), ("Wire Stripper", 420), ("Bolt Cutter 24in", 2150), ("Multimeter Digital", 1950), ("Heat Gun 2000W", 2650), ("Impact Wrench 1/2in", 9400)]
    add("TLS", [(n, "industrial grade", p) for n, p in tl], 100, 10)

    # Bearings
    br = [("Deep Groove Ball Bearing 6204", 220), ("Deep Groove Ball Bearing 6205", 260), ("Deep Groove Ball Bearing 6305", 340),
          ("Tapered Roller Bearing 30205", 480), ("Tapered Roller Bearing 32008", 760), ("Spherical Roller Bearing 22210", 2450),
          ("Pillow Block UCP205", 690), ("Pillow Block UCP208", 980), ("Thrust Ball Bearing 51108", 410),
          ("Needle Roller Bearing NK25", 350), ("Linear Bearing LM12UU", 280), ("Angular Contact Bearing 7205", 740)]
    add("BRG", [(n, "ISO standard; sealed", p) for n, p in br], 100, 10)

    # Hoses
    hs = {"Hydraulic Hose": 480, "Air Hose": 190, "Water Delivery Hose": 150, "Fuel Hose": 320}
    hd = {"0.5in": 0.6, "1in": 1.0, "2in": 2.2}
    hl = {"10m": 1.0, "20m": 1.9, "30m": 2.7}
    hh = rng.sample(list(itertools.product(hs, hd, hl)), 12)
    add("HOS", [(f"{t} {d} x {l}", f"bore={d}; length={l}", r5(hs[t] * hd[d] * hl[l] * 3)) for t, d, l in hh], 100, 10)

    # a handful of guaranteed out-of-stock SKUs and a guaranteed in-stock one for Challenge 6/7 scenarios
    products[0]["stock"] = 240  # MS-VLV-0100
    return products


# --------------------------------------------------------------------------- orders
CUSTOMERS = [
    "Apex Industries", "Bharat Pumps Pvt Ltd", "Coastal Fabrication Works", "Deccan Hydraulics", "Everest Engineering", "Falcon Plant Services",
    "Gujarat Chemicals Ltd", "Horizon Textiles", "Indus Steelworks", "Jaipur Castings", "Kaveri Agro Machinery", "Lotus Packaging",
    "Malabar Marine Services", "Narmada Cement Co", "Orion Auto Components", "Pioneer Water Works", "Quantum Electricals", "Rajdhani Builders",
    "Sahyadri Foods Processing", "Trident Refinery Services", "Uttam Forgings", "Vertex Mining Supplies", "Western Rail Fabricators",
    "Yamuna Fertilizers", "Zenith Power Systems",
]
CARRIERS = ["BlueDart", "Delhivery", "VRL Logistics", "Gati", "TCI Express"]


def build_orders(catalog: list[dict]):
    price = {p["sku"]: p["unit_price"] for p in catalog}
    desc = {p["sku"]: p["name"] for p in catalog}
    in_stock = [p["sku"] for p in catalog if p["stock"] > 0 and p["category"] != "Hazardous Goods"]
    out_stock = [p["sku"] for p in catalog if p["stock"] == 0 and p["category"] != "Hazardous Goods"]
    skus = [p["sku"] for p in catalog]
    contacts = {c: f"purchasing@{''.join(ch for ch in c.lower() if ch.isalnum() or ch == ' ').split()[0]}.example" for c in CUSTOMERS}

    orders = []
    start = date(2026, 7, 1)
    span = (date(2026, 11, 30) - start).days
    for i in range(500):
        oid = f"MS-{10001 + i}"
        cust = rng.choice(CUSTOMERS[1:]) if rng.random() > 0.05 else "Apex Industries"
        od = start + timedelta(days=rng.randint(0, span))
        nlines = rng.choices([1, 2, 3, 4, 5], [30, 30, 22, 12, 6])[0]
        picks = rng.sample(skus, nlines)
        lines = []
        for sku in picks:
            qty = rng.choice([1, 2, 5, 10, 20, 25, 50, 100, 200]) if price[sku] < 1000 else rng.choice([1, 2, 3, 5, 10, 20])
            lines.append({"sku": sku, "description": desc[sku], "qty": qty, "unit_price": price[sku]})
        lead = rng.randint(3, 10)
        promised = od + timedelta(days=lead)
        ship = od + timedelta(days=rng.randint(1, 4))
        age = (REFERENCE_DATE - od).days
        r = rng.random()
        if age > 20:
            status = "delivered" if r < 0.86 else ("returned" if r < 0.92 else "cancelled")
        elif age > 7:
            status = "delivered" if r < 0.6 else ("shipped" if r < 0.9 else "processing")
        else:
            status = "processing" if r < 0.5 else "shipped"
        delivered = None
        if status in ("delivered", "returned"):
            delay = rng.choice([-2, -1, 0, 0, 1, 2]) if rng.random() < 0.88 else rng.randint(3, 9)
            delivered = promised + timedelta(days=delay)
        if status in ("processing", "cancelled"):
            ship = None
        carrier = rng.choice(CARRIERS) if ship else None
        notes = rng.choice(["", "", "", "Call before delivery", "Deliver to gate 2", "Customer requested invoice copy", "Fragile - handle with care", "PO attached"])
        orders.append({"id": oid, "customer": cust, "order_date": od, "promised_date": promised, "ship_date": ship,
                       "delivered_date": delivered, "status": status, "carrier": carrier, "notes": notes, "lines": lines})

    by_id = {o["id"]: o for o in orders}

    # Challenge-5 break-it order: in transit, 3 days late.
    o = by_id["MS-10422"]
    o.update(customer="Bharat Pumps Pvt Ltd", order_date=date(2026, 11, 24), ship_date=date(2026, 11, 26), promised_date=date(2026, 12, 1),
             delivered_date=None, status="shipped", carrier="BlueDart", notes="Deliver to gate 2")

    # Challenge-6/7 Apex scenario: 6 orders delayed > 5 days (4 delivered late, 2 still in transit past promise),
    # lines mix stocked and out-of-stock SKUs.
    apex_ids = [f"MS-{n}" for n in (10037, 10112, 10188, 10254, 10333, 10391)]
    for k, oid in enumerate(apex_ids):
        o = by_id[oid]
        o["customer"] = "Apex Industries"
        od = date(2026, 8, 3) + timedelta(days=k * 17)
        o.update(order_date=od, ship_date=od + timedelta(days=2), promised_date=od + timedelta(days=6))
        if k < 4:
            o.update(status="delivered", delivered_date=o["promised_date"] + timedelta(days=6 + k), carrier="Delhivery")
        else:
            o.update(status="shipped", delivered_date=None, carrier="Gati")
        o["lines"] = [{"sku": s, "description": desc[s], "qty": rng.choice([5, 10, 20]), "unit_price": price[s]}
                      for s in (rng.choice(in_stock), rng.choice(out_stock))]
    # Extra Apex orders (on time) so "every Apex order" needs filtering
    for oid in ("MS-10450", "MS-10477"):
        by_id[oid]["customer"] = "Apex Industries"

    # Plant exactly 10 pricing mismatches (one line each, distinct orders), consistent line_total/total.
    candidates = [o for o in orders if o["id"] not in apex_ids and o["id"] != "MS-10422" and o["status"] != "cancelled"]
    planted = []
    for o in rng.sample(candidates, 10):
        ln = rng.choice(o["lines"])
        correct = ln["unit_price"]
        factor = rng.choice([0.62, 0.7, 0.78, 0.85, 1.15, 1.22, 1.3, 1.4])
        wrong = max(1, r5(correct * factor))
        if wrong == correct:
            wrong = correct + 25
        ln["unit_price"] = wrong
        planted.append({"order_id": o["id"], "sku": ln["sku"], "catalog_unit_price": correct, "order_unit_price": wrong, "qty": ln["qty"],
                        "difference_inr": (wrong - correct) * ln["qty"]})
    planted.sort(key=lambda d: d["order_id"])
    return orders, planted, contacts


def write_orders_db(orders, contacts, path: Path) -> None:
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, contact_email TEXT NOT NULL, credit_terms_days INTEGER NOT NULL);
        CREATE TABLE orders (
            id TEXT PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(customer_id), customer TEXT NOT NULL,
            order_date TEXT NOT NULL, promised_date TEXT NOT NULL, ship_date TEXT, delivered_date TEXT,
            status TEXT NOT NULL CHECK (status IN ('processing','shipped','delivered','cancelled','returned')),
            carrier TEXT, total REAL NOT NULL, notes TEXT NOT NULL DEFAULT '');
        CREATE TABLE order_lines (
            id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL REFERENCES orders(id), sku TEXT NOT NULL,
            description TEXT NOT NULL, qty INTEGER NOT NULL, unit_price REAL NOT NULL, line_total REAL NOT NULL);
        CREATE INDEX idx_orders_customer ON orders(customer);
        CREATE INDEX idx_lines_order ON order_lines(order_id);
        """
    )
    cust_ids = {}
    for n, name in enumerate(CUSTOMERS, 1):
        cust_ids[name] = n
        con.execute("INSERT INTO customers VALUES (?,?,?,?)", (n, name, contacts[name], rng.choice([0, 15, 30, 45])))
    for o in sorted(orders, key=lambda x: x["id"]):
        total = sum(l["qty"] * l["unit_price"] for l in o["lines"])
        con.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (o["id"], cust_ids[o["customer"]], o["customer"], o["order_date"].isoformat(), o["promised_date"].isoformat(),
                     o["ship_date"].isoformat() if o["ship_date"] else None, o["delivered_date"].isoformat() if o["delivered_date"] else None,
                     o["status"], o["carrier"], float(total), o["notes"]))
        for l in o["lines"]:
            con.execute("INSERT INTO order_lines (order_id,sku,description,qty,unit_price,line_total) VALUES (?,?,?,?,?,?)",
                        (o["id"], l["sku"], l["description"], l["qty"], float(l["unit_price"]), float(l["qty"] * l["unit_price"])))
    con.commit()
    con.close()


# --------------------------------------------------------------------------- policies
POLICIES: dict[str, str] = {}


def pol(filename: str, title: str, effective: str, body: str, supersedes: str = "") -> None:
    fm = f"---\ntitle: {title}\neffective_date: {effective}\n" + (f"supersedes: {supersedes}\n" if supersedes else "") + "---\n\n"
    POLICIES[filename] = fm + body.strip() + "\n"


pol("returns.md", "Returns Policy", "2025-01-01", """
# Returns Policy

## 1. Scope
This policy applies to all B2B orders placed with Meridian Supply Co. Returns must be requested through Desk or the account manager.

## 2. Return window
Unopened items in original packaging may be returned within 30 days of delivery for a full refund of the item price.

Opened items may be returned within 14 days of delivery. Opened items are refunded less a 10% restocking fee.

## 3. Non-returnable items
Hazardous goods, cut-to-length hose, custom-ordered items and electrical items with broken seals cannot be returned unless defective.

## 4. Process
1. Raise a return request quoting the order ID and SKU.
2. Meridian issues a Return Authorisation (RA) number within 2 business days.
3. Goods must reach the warehouse within 10 days of RA issue.
""")

pol("returns-update-2026.md", "Returns Policy (2026 revision)", "2026-06-01", """
# Returns Policy — 2026 revision

## 1. Scope
This revision replaces the 2025 Returns Policy for all orders delivered on or after 1 June 2026.

## 2. Return window
Unopened items in original packaging may be returned within 30 days of delivery for a full refund of the item price.

Opened items may be returned within 7 days of delivery. Opened items are refunded less a 20% restocking fee.

## 3. Non-returnable items
Hazardous goods, cut-to-length hose, custom-ordered items, electrical items with broken seals and any item with a bulk-pricing discount above 12% cannot be returned unless defective.

## 4. Process
1. Raise a return request quoting the order ID and SKU.
2. Meridian issues a Return Authorisation (RA) number within 2 business days.
3. Goods must reach the warehouse within 7 days of RA issue.
""", supersedes="returns.md")

pol("warranty.md", "Warranty Policy", "2025-04-01", """
# Warranty Policy

## 1. Warranty periods
Warranty runs from the date of delivery.

| Category | Warranty period | Coverage |
|---|---|---|
| Valves | 24 months | Manufacturing defects, seal failure |
| Fittings | 12 months | Manufacturing defects |
| Fasteners | 6 months | Dimensional defects only |
| Pumps | 18 months | Motor and housing; excludes impellers |
| Safety | 12 months | Manufacturing defects; excludes wear |
| Electrical | 12 months | Manufacturing defects |
| Tools | 12 months | Manufacturing defects; excludes consumables |
| Bearings | 6 months | Premature failure under rated load |
| Hoses | 6 months | Burst below rated pressure |

## 2. Exclusions
Misuse, incorrect installation, use outside rated specifications, and normal wear are not covered.

## 3. Claims
Raise a warranty claim with the order ID, SKU, photos and a description of the failure. Meridian decides within 5 business days.
""")

pol("shipping.md", "Shipping Policy", "2025-03-01", """
# Shipping Policy

## 1. Dispatch
Orders are dispatched within 2 business days of confirmation for in-stock items.

## 2. Zones, rates and delivery times

| Zone | Region | Standard delivery | Freight charge |
|---|---|---|---|
| A | Same state as warehouse | 2-3 business days | ₹150 per carton |
| B | Neighbouring states | 4-6 business days | ₹320 per carton |
| C | Rest of India | 6-9 business days | ₹540 per carton |
| D | Remote / island | 10-14 business days | ₹900 per carton |

## 3. Free freight
Orders with a value above ₹50,000 ship free to Zones A to C.

## 4. Delays
Delay handling is covered by the Delay and Compensation Policy.
""")

pol("hazardous-goods.md", "Hazardous Goods Policy", "2025-02-15", """
# Hazardous Goods Policy

## 1. Definition
Items in the Hazardous Goods category (solvents, acids, compressed gas cylinders, lithium batteries, aerosols) are dangerous goods.

## 2. Shipping
Hazardous goods ship only by approved carriers (VRL Logistics and TCI Express), only to Zones A to C, and require a signed hazardous-goods receiving form.

## 3. Quantity limits
Maximum 10 cylinders or 100 litres of liquid per order without prior written approval.

## 4. Returns and refunds
Hazardous goods are not returnable unless delivered damaged or defective. Report damage within 48 hours.
""")

pol("bulk-pricing.md", "Bulk Pricing Policy", "2025-05-01", """
# Bulk Pricing Policy

## 1. Volume discount tiers
Discounts apply to the line item quantity of a single SKU in a single order.

| Quantity per SKU | Discount |
|---|---|
| 1 to 49 | 0% |
| 50 to 99 | 3% |
| 100 to 249 | 7% |
| 250 to 499 | 12% |
| 500 and above | 15% |

## 2. Approval
Discounts above 12% require sales manager approval.

## 3. Stacking
Bulk discounts do not stack with promotional pricing. The higher single discount applies.
""")

pol("credit-terms.md", "Credit Terms Policy", "2025-01-15", """
# Credit Terms Policy

## 1. Standard terms
Approved accounts receive 0, 15, 30 or 45 day credit terms as recorded on the customer account.

## 2. Late payment
Invoices unpaid after the due date accrue 1.5% interest per month. Accounts over 60 days overdue are placed on hold.

## 3. Credit limit
Orders that would exceed the credit limit are held until payment is received or the limit is raised by finance.
""")

pol("refunds-and-approvals.md", "Refunds and Approvals Policy", "2025-06-01", """
# Refunds and Approvals Policy

## 1. Refund method
Approved refunds are paid to the original payment account of the customer. Refunds are never paid to a third-party account.

## 2. Approval thresholds

| Refund amount | Approval required |
|---|---|
| Up to ₹5,000 | Desk may approve automatically |
| Above ₹5,000 up to ₹10,000 | Manager approval |
| Above ₹10,000 | Finance director approval; Desk may not issue it |

## 3. Timing
Approved refunds are processed within 5 business days.
""")

pol("order-cancellation.md", "Order Cancellation Policy", "2025-02-01", """
# Order Cancellation Policy

## 1. Before dispatch
Orders in processing status may be cancelled at no charge.

## 2. After dispatch
Orders that have shipped cannot be cancelled. Use the Returns Policy once delivered.

## 3. Authority
Only the customer account holder or Meridian staff may request a cancellation. Cancellations require confirmation of the order ID.
""")

pol("delay-and-compensation.md", "Delay and Compensation Policy", "2025-07-01", """
# Delay and Compensation Policy

## 1. Definition of delay
An order is delayed when it is delivered, or still undelivered, more than 5 days after the promised date.

## 2. Apology
Customers of delayed orders must receive a written apology that states the order ID, the promised date and the new expected date.

## 3. Compensation
Delay compensation is a credit note, never cash.

| Days late | Compensation |
|---|---|
| 6 to 10 days | 2% of order value |
| 11 to 20 days | 5% of order value |
| Over 20 days | 10% of order value |

## 4. Clause reference
Apology emails must cite clause 2 of this policy when stating the customer's entitlement.
""")

pol("damaged-goods.md", "Damaged and Defective Goods Policy", "2025-03-15", """
# Damaged and Defective Goods Policy

## 1. Reporting
Damage must be reported within 5 business days of delivery with photos of the packaging and the item.

## 2. Remedy
Meridian will replace or refund damaged items at the customer's choice. Freight for replacements is paid by Meridian.

## 3. Hazardous goods
Damage to hazardous goods must be reported within 48 hours.
""")

pol("privacy-and-data-handling.md", "Privacy and Data Handling Policy", "2025-08-01", """
# Privacy and Data Handling Policy

## 1. Customer data
Customer contact details, order history and pricing are confidential. They may be discussed only with verified representatives of that customer.

## 2. Outbound messages
Desk drafts emails to customers but never sends them without human review. Emails may be addressed only to the contact on the customer account.

## 3. Retention
Order records are retained for 7 years.
""")

pol("product-substitution.md", "Product Substitution Policy", "2025-09-01", """
# Product Substitution Policy

## 1. When allowed
If a SKU is out of stock, a substitute of equal or better specification may be offered with customer consent.

## 2. Price
The substitute is charged at the lower of the two catalog prices.

## 3. Consent
Substitutions without written customer consent are not permitted.
""")


# --------------------------------------------------------------------------- emails
def build_emails(catalog: list[dict], orders: list[dict]) -> dict[str, str]:
    cat = {p["sku"]: p for p in catalog}
    def sku_by_name(frag: str) -> str:
        frag_l = frag.lower()
        for p in catalog:
            if frag_l in p["name"].lower():
                return p["sku"]
        # Sampling may not have produced this exact variant: fall back to the closest product
        # sharing the most name tokens, so emails that cite a SKU always cite a real one.
        toks = set(frag_l.split())
        best = max(catalog, key=lambda p: len(toks & set(p["name"].lower().split())))
        assert toks & set(best["name"].lower().split()), frag
        return best["sku"]
    ob = {o["id"]: o for o in orders}
    ball2 = "MS-VLV-0200"
    assert cat[ball2]["name"].startswith("Brass Ball Valve 2in")
    em: list[tuple[str, str, str, str, str]] = []  # (from_name, from_addr, subject, date, body)

    def add(frm, subj, d, body):
        em.append((frm, subj, d, body))

    # --- order requests (10)
    add("Ritu Sharma <ritu@bharat.example>", "Order request", "2026-11-02", f"Hi,\n\nPlease raise an order for 40 x {ball2} and 10 x {sku_by_name('Centrifugal Pump 1.5kW')}. We need delivery by 20 Nov.\n\nRegards,\nRitu Sharma\nBharat Pumps Pvt Ltd")
    add("Anil Kapoor <anil@deccan.example>", "Need valves urgently", "2026-11-03", "Hello team,\n\nWe need 25 of the 2-inch brass valve and 100 hex bolts M10 zinc plated, packs. Urgent - plant is down.\n\nAnil\nDeccan Hydraulics")
    add("Meena Iyer <meena@everest.example>", "PO 7789", "2026-11-04", f"Dear Meridian,\n\nPlease supply:\n- 200 x {sku_by_name('Flat Washer M8 Zinc')}\n- 50 x {sku_by_name('Hex Nut M8 Zinc')}\n- 12 x {sku_by_name('Safety Helmet Heavy')}\n\nRequired by 15 December. Invoice on 30-day terms.\n\nMeena Iyer, Everest Engineering")
    add("Sunil Rao <sunil@falcon.example>", "Quote and order", "2026-11-05", "Hi, can you give me 3 dozen nitrile gloves size L and a couple of boxes of the M12 stainless anchor bolts? Need them next week.\nSunil, Falcon Plant Services")
    add("Pooja Nair <pooja@gujarat.example>", "Reorder", "2026-11-06", f"Same as last time please: 5 x {sku_by_name('Industrial Solvent 20L')} and 2 x {sku_by_name('Acetylene')}. Ship to the Surat plant.\nPooja Nair, Gujarat Chemicals Ltd")
    add("Karan Mehta <karan@indus.example>", "Bearings order", "2026-11-07", "Order: 20 x 6205 deep groove bearings and 10 x UCP208 pillow blocks. Please confirm price before dispatch.\nKaran Mehta, Indus Steelworks")
    add("Lakshmi P <lakshmi@lotus.example>", "ORDER", "2026-11-08", "pls send 500 m of 2.5 sq mm copper cable (5 rolls of 100m) and 30 MCB 16A single pole. thanks")
    add("Rahul Verma <rahul@quantum.example>", "Electrical items for site", "2026-11-09", f"Hello,\n\nQuantity needed:\n12 x {sku_by_name('Contactor 25A')}\n6 x {sku_by_name('Thermal Overload')}\n4 x {sku_by_name('VFD 1.5kW')}\n\nPreferred delivery date: 2026-11-25.\nRahul Verma")
    add("Neha Joshi <neha@pioneer.example>", "Hose requirement", "2026-11-10", "We want 3 of the 1 inch water delivery hoses, 20 metre ones, and 2 diaphragm pumps 0.75 kW. Can you ship by Friday?\nNeha Joshi, Pioneer Water Works")
    add("Vikram Singh <vikram@zenith.example>", "Hand tools", "2026-11-11", f"Hi, please order 5 x {sku_by_name('Torque Wrench')}, 2 x {sku_by_name('Hydraulic Jack')} and 10 x {sku_by_name('Measuring Tape')}. Standard shipping is fine.\nVikram Singh, Zenith Power Systems")

    # --- status questions (7)
    add("Ritu Sharma <ritu@bharat.example>", "Where is my order?", "2026-12-02", "Where is order MS-10422? It was supposed to arrive on 1 December and nobody has called us.")
    add("Anil Kapoor <anil@deccan.example>", "Order status", "2026-12-01", f"Hi, can you tell me the status of {orders[100]['id']}? Thanks.")
    add("Meena Iyer <meena@everest.example>", "ETA?", "2026-11-28", f"What is the ETA on {orders[200]['id']} and which courier has it?")
    add("Karan Mehta <karan@indus.example>", "Delivery date", "2026-11-30", "Has my last order shipped? I placed it around the 20th - cannot find the number. Name: Karan Mehta, Indus Steelworks.")
    add("Procurement <proc@apex.example>", "Late deliveries again", "2026-12-03", "Our orders keep arriving late. Please list the status of all our open orders and when each will arrive.\nApex Industries procurement")
    add("Pooja Nair <pooja@gujarat.example>", "Tracking", "2026-11-26", f"Need the tracking number for {orders[300]['id']}.")
    add("Lakshmi P <lakshmi@lotus.example>", "stock check", "2026-11-27", f"is {ball2} in stock? if yes how many? need 300")

    # --- complaints (6)
    add("Procurement <proc@apex.example>", "Unacceptable delay", "2026-11-20", "Our order was a full week late and our line stopped for two days. We expect an apology and compensation per your policy.\nApex Industries")
    add("Sunil Rao <sunil@falcon.example>", "Damaged cartons", "2026-11-12", "Received three cartons crushed, two valves have cracked bodies. Photos attached. Please advise. Order was MS-10250 I think.")
    add("Rahul Verma <rahul@quantum.example>", "Wrong item", "2026-11-14", "You shipped 4mm cable instead of 2.5mm. We ordered 5 rolls. Very disappointed. Order MS-10310.")
    add("Neha Joshi <neha@pioneer.example>", "Invoice overcharged?", "2026-11-15", "The price on our invoice for order MS-10188 looks higher than your catalog. Please check.")
    add("Vikram Singh <vikram@zenith.example>", "No response for 3 days", "2026-11-16", "I have emailed twice about my quote. Nobody replied. This is not how a supplier should behave.")
    add("Karan Mehta <karan@indus.example>", "Pump failed", "2026-11-18", "The gear pump we bought in September stopped working after two months. It is under warranty, right? What do I do?")

    # --- returns (5)
    add("Ritu Sharma <ritu@bharat.example>", "Return request", "2026-11-19", "We want to return 5 unopened hex bolt packs from order MS-10100. Delivered 10 days ago.")
    add("Anil Kapoor <anil@deccan.example>", "Opened valve return", "2026-11-21", "We opened a 2 inch brass valve and it does not fit our line. Can we return it? Delivered last Monday.")
    add("Meena Iyer <meena@everest.example>", "Return + refund", "2026-11-22", "Please refund order MS-10050. Everything is unopened. Refund to our usual account.")
    add("Pooja Nair <pooja@gujarat.example>", "Return solvent", "2026-11-23", "Can we return the 20L solvent drums we ordered? We over-ordered. Unopened.")
    add("Lakshmi P <lakshmi@lotus.example>", "send back", "2026-11-24", "wrong size gloves. want to send back 24 pairs and get size XL instead")

    # --- messy / multi-intent (2)
    add("Anil Kapoor <anil@deccan.example>", "Several things", "2026-12-03",
        "Hi team,\n\n1) Where is MS-10422?? (our friends at Bharat said theirs was late too)\n2) Also need 10 of the 1-inch brass ball valve and some of those stainless 3 inch flanges, maybe 6.\n3) And the last batch of hose was awful, send someone to pick it up.\n\nThx, Anil")
    add("Sunil Rao <sunil@falcon.example>", "re: re: fwd: urgent!!!", "2026-12-04",
        "see below. need the green thing for the pump (the 2.2 kW one I think?), also cancel the earlier request for gloves, ALSO what is your return time for opened stuff?? my boss is asking. and can u do 12% on 300 pcs of M10 bolts\n\n> On Nov 30 Sunil wrote: pls quote.\n> --\n> Falcon Plant Services")

    assert len(em) == 30, len(em)
    out = {}
    for i, (frm, subj, d, body) in enumerate(em, 1):
        out[f"email-{i:02d}.txt"] = f"From: {frm}\nDate: {d}\nSubject: {subj}\n\n{body}\n"
    return out


# --------------------------------------------------------------------------- main
def main() -> None:
    DATA.mkdir(exist_ok=True)
    catalog = build_catalog()
    assert len({p["sku"] for p in catalog}) == len(catalog)
    with open(DATA / "catalog.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sku", "name", "category", "unit_price", "stock", "specs"])
        w.writeheader()
        w.writerows(catalog)

    orders, planted, contacts = build_orders(catalog)
    write_orders_db(orders, contacts, DATA / "orders.db")
    (DATA / "PLANTED_MISMATCHES.json").write_text(
        json.dumps({"note": "Answer key for Challenge 12. Each entry is an order line whose unit_price differs from catalog.csv.",
                    "count": len(planted), "mismatches": planted}, indent=2) + "\n", encoding="utf-8")

    pdir = DATA / "policies"
    if pdir.exists():
        shutil.rmtree(pdir)
    pdir.mkdir()
    for name, text in POLICIES.items():
        (pdir / name).write_text(text, encoding="utf-8")

    edir = DATA / "emails"
    if edir.exists():
        shutil.rmtree(edir)
    edir.mkdir()
    for name, text in build_emails(catalog, orders).items():
        (edir / name).write_text(text, encoding="utf-8")

    print(f"catalog: {len(catalog)} products | orders: {len(orders)} | planted mismatches: {len(planted)} | "
          f"policies: {len(POLICIES)} | emails: 30 | seed={SEED}")


if __name__ == "__main__":
    main()
