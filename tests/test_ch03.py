import csv
import inspect
import json
from pathlib import Path

import anthropic
import httpx2 as httpx
import pytest
from pydantic import ValidationError

from desk.config import Settings
from desk.extract import MAX_REPAIRS, extract_email, parse_and_validate, run_batch
from desk.extract_eval import accuracy_report, check_skus, compare, load_jsonl
from desk.llm import DeskError, MockBackend
from desk.schema import OrderRequest, provider_json_schema

ROOT = Path(__file__).resolve().parent.parent
S = Settings(provider="mock", api_key=None, model="m", price_in=3.0, price_out=15.0, timeout_s=5, base_backoff_s=0.0)
EMAIL1 = (ROOT / "data/emails/email-01.txt").read_text()


def base(**kw):
    d = dict(customer="Acme", intent="order", secondary_intents=[], order_ids=[], requested_date=None, urgency="normal", confidence=0.9,
             line_items=[dict(sku="MS-VLV-0200", description=None, quantity=2, unit=None, for_intent="order")])
    d.update(kw)
    return d


# ---------------------------------------------------------------- schema
def test_valid_request_parses():
    r = OrderRequest.model_validate(base())
    assert r.line_items[0].sku == "MS-VLV-0200"


@pytest.mark.parametrize("patch,msg", [
    (dict(intent="refund"), "intent"),
    (dict(urgency="asap"), "urgency"),
    (dict(confidence=1.5), "between 0 and 1"),
    (dict(requested_date="next week"), "YYYY-MM-DD"),
    (dict(requested_date="2026-13-45"), "YYYY-MM-DD"),
    (dict(order_ids=["10422"]), "MS-10422"),
    (dict(secondary_intents=["order"]), "must not repeat the primary"),
    (dict(secondary_intents=["status", "status"]), "duplicates"),
    (dict(extra_field=1), "Extra inputs"),
    (dict(line_items=[dict(sku="valve-2in", description=None, quantity=1, unit=None, for_intent="order")]), "MS-XXX-0000"),
    (dict(line_items=[dict(sku="MS-VLV-0200", description=None, quantity=0, unit=None, for_intent="order")]), "positive"),
    (dict(line_items=[dict(sku="MS-VLV-0200", description=None, quantity="three", unit=None, for_intent="order")]), "quantity"),
    (dict(line_items=[dict(sku=None, description=" ", quantity=1, unit=None, for_intent="order")]), "sku or a description"),
    (dict(line_items=[dict(sku="MS-VLV-0200", description=None, quantity=1, unit=None, for_intent="return")]), "not the primary or a secondary"),
    (dict(line_items=[]), "no line item has for_intent 'order'"),
])
def test_schema_rejects(patch, msg):
    with pytest.raises(ValidationError, match=msg):
        OrderRequest.model_validate(base(**patch))


def test_multi_intent_is_explicit():
    r = OrderRequest.model_validate(base(intent="status", secondary_intents=["order"], order_ids=["MS-10422"]))
    assert r.intent == "status" and r.secondary_intents == ["order"] and r.line_items[0].for_intent == "order"


def test_provider_schema_is_closed_and_ref_free():
    s = provider_json_schema()
    txt = json.dumps(s)
    assert "$ref" not in txt and "$defs" not in txt
    def walk(n):
        if isinstance(n, dict):
            if n.get("type") == "object":
                assert n["additionalProperties"] is False and set(n["required"]) == set(n["properties"])
            for v in n.values(): walk(v)
        elif isinstance(n, list):
            for v in n: walk(v)
    walk(s)
    assert s["properties"]["intent"]["enum"] == ["order", "status", "complaint", "return", "other"]


def test_request_matches_real_sdk_signature():
    mb = MockBackend()
    extract_email(EMAIL1, "email-01.txt", S, backend=mb)
    inspect.signature(anthropic.Anthropic(api_key="x").messages.create).bind(**mb.last_request)
    assert mb.last_request["output_config"]["format"]["type"] == "json_schema"


# ---------------------------------------------------------------- parse / repair loop
def test_parse_errors_are_readable():
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_and_validate("Sure! {broken")
    with pytest.raises(ValueError, match="JSON object"):
        parse_and_validate("[1,2]")


def test_clean_first_attempt(monkeypatch):
    monkeypatch.delenv("DESK_MOCK_BAD", raising=False)
    r = extract_email(EMAIL1, "email-01.txt", S, backend=MockBackend())
    assert r.status == "valid" and r.attempts == 1 and r.request.line_items[0].quantity == 40


@pytest.mark.parametrize("mode", ["invalid-first", "bad-sku-first"])
def test_repair_succeeds_on_second_attempt_and_feeds_the_error_back(monkeypatch, mode):
    monkeypatch.setenv("DESK_MOCK_BAD", mode)
    mb = MockBackend()
    r = extract_email(EMAIL1, "email-01.txt", S, backend=mb)
    assert r.status == "valid" and r.attempts == 2 and len(r.error_history) == 1
    msgs = mb.last_request["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert "previous output was invalid" in msgs[2]["content"] and r.error_history[0][0] in msgs[2]["content"]


def test_gives_up_after_exactly_two_repairs(monkeypatch):
    monkeypatch.setenv("DESK_MOCK_BAD", "always")
    mb = MockBackend()
    r = extract_email(EMAIL1, "email-01.txt", S, backend=mb)
    assert MAX_REPAIRS == 2 and r.status == "needs_review" and r.attempts == 3 and mb.calls == 3 and r.request is None
    assert r.errors and r.last_raw


# ---------------------------------------------------------------- batch
def _emails(tmp_path, n=4):
    d = tmp_path / "emails"; d.mkdir()
    for i in range(n):
        (d / f"e{i}.txt").write_text(EMAIL1)
    return d


def test_batch_writes_results_and_every_email_is_valid_or_in_review(tmp_path, monkeypatch):
    monkeypatch.setenv("DESK_MOCK_BAD", "always")
    d = _emails(tmp_path)
    res = run_batch(d, tmp_path / "results.jsonl", tmp_path / "nr.jsonl", S, backend=MockBackend())
    rows, review = load_jsonl(tmp_path / "results.jsonl"), load_jsonl(tmp_path / "nr.jsonl")
    assert len(rows) == 4 and len(review) == 4
    assert all(r["status"] in ("valid", "needs_review") for r in rows)
    assert all(r["request"] is None for r in rows if r["status"] == "needs_review")


def test_batch_mixed_valid_and_review(tmp_path, monkeypatch):
    monkeypatch.delenv("DESK_MOCK_BAD", raising=False)
    d = tmp_path / "emails"; d.mkdir()
    (d / "a.txt").write_text(EMAIL1)
    (d / "b.txt").write_text((ROOT / "data/emails/email-02.txt").read_text())  # mock cannot find lines -> needs_review
    run_batch(d, tmp_path / "r.jsonl", tmp_path / "nr.jsonl", S, backend=MockBackend())
    st = {r["file"]: r["status"] for r in load_jsonl(tmp_path / "r.jsonl")}
    assert st == {"a.txt": "valid", "b.txt": "needs_review"}
    assert [r["file"] for r in load_jsonl(tmp_path / "nr.jsonl")] == ["b.txt"]


def test_provider_outage_is_recorded_not_fatal(tmp_path):
    class Down:
        def create(self, **kw):
            raise anthropic.APIConnectionError(message="down", request=httpx.Request("POST", "http://x"))
    d = _emails(tmp_path, 2)
    res = run_batch(d, tmp_path / "r.jsonl", tmp_path / "nr.jsonl", S, backend=Down(), sleep=lambda s: None)
    assert [r.status for r in res] == ["needs_review"] * 2 and "provider error" in res[0].errors[0]


def test_empty_email_dir_is_a_clear_error(tmp_path):
    (tmp_path / "e").mkdir()
    with pytest.raises(DeskError, match="No .txt emails"):
        run_batch(tmp_path / "e", tmp_path / "r.jsonl", tmp_path / "n.jsonl", S, backend=MockBackend())


# ---------------------------------------------------------------- evaluation
LABEL = dict(file="x", customer="Acme", intent="status", secondary_intents=["order"], order_ids=["MS-10422"], requested_date=None, urgency="normal",
             line_items=[dict(sku=None, description="brass valve", quantity=10, unit=None, for_intent="order")])


def pred(**kw):
    return OrderRequest.model_validate(base(intent="status", secondary_intents=["order"], order_ids=["MS-10422"],
                                            line_items=[dict(sku="MS-VLV-0110", description=None, quantity=10, unit=None, for_intent="order")], **kw)).model_dump()


def test_compare_all_correct_and_sku_ignored_for_description_labels():
    assert all(compare(pred(), LABEL).values())


def test_compare_flags_each_wrong_field():
    wrong = pred(customer="Other", urgency="high", requested_date="2026-01-01")
    wrong["intent"] = "order"; wrong["secondary_intents"] = []; wrong["order_ids"] = []
    wrong["line_items"][0]["quantity"] = 11
    assert not any(compare(wrong, LABEL).values())


def test_compare_extra_predicted_line_is_wrong():
    p = pred(); p["line_items"].append(dict(sku="MS-VLV-0200", description=None, quantity=3, unit=None, for_intent="order"))
    assert compare(p, LABEL)["line_items"] is False


def test_accuracy_report_counts_needs_review_as_wrong(tmp_path):
    lab = tmp_path / "l.jsonl"; lab.write_text(json.dumps(LABEL | {"file": "a"}) + "\n" + json.dumps(LABEL | {"file": "b"}) + "\n")
    res = tmp_path / "r.jsonl"
    res.write_text(json.dumps({"file": "a", "status": "valid", "request": pred()}) + "\n" +
                   json.dumps({"file": "b", "status": "needs_review", "request": None}) + "\n")
    text, per = accuracy_report(res, lab)
    assert per["intent"] == [1, 2] and "needs_review" in text and "50%" in text


def test_check_skus_counts_nonexistent(tmp_path):
    cat = tmp_path / "c.csv"; cat.write_text("sku,name\nMS-VLV-0200,x\n")
    r = pred(); r["line_items"] = [dict(sku="MS-VLV-0200", description=None, quantity=1, unit=None, for_intent="order"),
                                   dict(sku="MS-VLV-9999", description=None, quantity=1, unit=None, for_intent="order")]
    res = tmp_path / "r.jsonl"; res.write_text(json.dumps({"file": "a", "status": "valid", "request": r}) + "\n")
    text, total, bad = check_skus(res, cat)
    assert (total, bad) == (2, 1) and "MS-VLV-9999" in text


def test_labels_are_well_formed_and_reference_real_files():
    labels = load_jsonl(ROOT / "data/labels/extraction_labels.jsonl")
    assert len(labels) == 15 and len({l["file"] for l in labels}) == 15
    skus = {r["sku"] for r in csv.DictReader(open(ROOT / "data/catalog.csv"))}
    for l in labels:
        assert (ROOT / "data/emails" / l["file"]).is_file()
        for li in l["line_items"]:
            assert li["sku"] is None or li["sku"] in skus
        OrderRequest.model_validate({**{k: l[k] for k in l if k != "file"}, "confidence": 1.0})
