"""Per-provider endpoints: one OpenRouter listing served by several
companies, each with its own price, limits, quantization and features.
Read (app/connectors/openrouter.py), stored as endpoint Deployments with
their own prices (app/connectors/base.py::ingest_endpoints), and checked one
by one when screening (app/services/recommender.py::screen_offerings).
"""
import datetime as dt
import json

import httpx
import pytest
from sqlalchemy import func, select

import app.connectors.openrouter as openrouter
from app.connectors.base import RawEndpoint, RawOffering, ingest
from app.models.catalog import Deployment, Offering
from app.models.measurement import EvidenceSource
from app.models.pricing import PricePoint
from app.models.types import EvidenceType, ProviderType
from app.services.cost import get_current_prices

NOW = dt.datetime.now(dt.timezone.utc)


def _evidence(db):
    e = EvidenceSource(type=EvidenceType.OFFICIAL_DOC.value, uri=openrouter.MODELS_URL, collected_at=NOW)
    db.add(e)
    db.flush()
    return e


def _ep(route, price_in, price_out, tools=True, context=200_000, tier=None, status=0, quantization="fp8"):
    return RawEndpoint(
        route=route, host_name=route.split("/")[0].title(), quantization=quantization, service_tier=tier, status=status,
        context_tokens=context, max_output_tokens=8_000, supports_tool_calling=tools, supports_json_schema_output=tools,
        price_input_per_token_usd=price_in / 1e6, price_output_per_token_usd=price_out / 1e6,
    )


def _listing(slug="acme/open-one", endpoints=None, price=(0.1, 0.2)):
    return RawOffering(
        developer_name="Acme", model_family=slug.split("/")[1], model_version=None, provider_model_name=slug,
        modalities=["text"], context_length=200_000, supports_tool_calling=True, supports_json_schema_output=True,
        supports_vision_input=False, price_input_per_token_usd=price[0] / 1e6, price_output_per_token_usd=price[1] / 1e6,
        endpoints=endpoints, endpoints_source_uri=openrouter.ENDPOINTS_URL.format(listing=slug),
    )


def _ingest(db, items):
    return ingest(db, "OpenRouter", ProviderType.HOST.value, items, _evidence(db))


def _deployments(db):
    return {d.route: d for d in db.execute(select(Deployment).where(Deployment.route.is_not(None))).scalars()}


THREE = [
    _ep("cheap/fp4", 0.1, 0.2, tools=False, quantization="fp4"),
    _ep("middle/fp8", 0.5, 1.0),
    _ep("pricey/bf16", 2.0, 4.0, quantization="bf16"),
]


# --- reading -------------------------------------------------------------------------------


def test_endpoints_are_parsed_with_unknowns_left_unknown():
    payload = {"data": {"endpoints": [
        {"tag": "a/fp8", "provider_name": "A", "quantization": "unknown", "service_tier": None, "status": 0,
         "context_length": 131072, "max_completion_tokens": None, "supported_parameters": ["tools", "response_format"],
         "pricing": {"prompt": "0.0000005", "completion": "0.000001"}},
        {"tag": "a/fp8", "provider_name": "A duplicate"},
        {"tag": "b", "provider_name": "B", "quantization": "fp4", "service_tier": "flex", "supported_parameters": [],
         "pricing": {"prompt": "-1", "completion": "0"}},
    ]}}
    a, b = openrouter.parse_endpoints(payload)
    assert (a.route, a.host_name, a.quantization, a.context_tokens, a.max_output_tokens) == ("a/fp8", "A", None, 131072, None)
    assert a.supports_tool_calling is True and a.supports_json_schema_output is True
    assert a.price_input_per_token_usd == 5e-7
    assert (b.quantization, b.service_tier, b.supports_tool_calling, b.price_input_per_token_usd) == ("fp4", "flex", False, -1.0)
    assert openrouter.parse_endpoints({"data": [{"id": "not endpoints"}]}) is None


def test_fetch_reads_each_listing_except_batch_and_survives_a_failure(monkeypatch):
    listings = {"data": [
        {"id": "acme/one", "name": "Acme: One", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
        {"id": "acme/one:batch", "name": "Acme: One (batch)", "pricing": {"prompt": "0.0000005", "completion": "0.000001"}},
        {"id": "acme/two", "name": "Acme: Two", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
    ]}
    asked = []

    class Resp:
        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass

    def fake_get(url, **kw):
        asked.append(url)
        if url == openrouter.MODELS_URL:
            return Resp(json.dumps(listings))
        if "acme/two" in url:
            raise httpx.ConnectError("refused")
        return Resp(json.dumps({"data": {"endpoints": [{"tag": "host/fp8", "provider_name": "Host", "pricing": {}}]}}))

    monkeypatch.setattr(openrouter.httpx, "get", fake_get)
    items, _, _ = openrouter.fetch_raw()
    by_id = {i.provider_model_name: i for i in items}
    assert [e.route for e in by_id["acme/one"].endpoints] == ["host/fp8"]
    assert by_id["acme/one"].endpoints_source_uri == "https://openrouter.ai/api/v1/models/acme/one/endpoints"
    assert by_id["acme/two"].endpoints is None  # couldn't be read: the endpoints on file are kept
    assert by_id["acme/one:batch"].endpoints is None and by_id["acme/one:batch"].endpoints_source_uri is None
    assert not any("one:batch/endpoints" in url for url in asked)


def test_only_a_failed_read_counts_as_failed(db_session):
    unread = _listing("acme/two", endpoints=None)  # asked for, not read
    never_asked = _listing("acme/one-batch", endpoints=None)
    never_asked.endpoints_source_uri = None
    assert _ingest(db_session, [unread, never_asked]).endpoint_reads_failed == 1


# --- storing -------------------------------------------------------------------------------


def test_endpoints_are_stored_with_their_own_prices(db_session):
    summary = _ingest(db_session, [_listing(endpoints=THREE)])
    assert (summary.endpoints_seen, summary.endpoints_created, summary.endpoint_prices_written) == (3, 3, 6)

    eps = _deployments(db_session)
    assert set(eps) == {"cheap/fp4", "middle/fp8", "pricey/bf16"}
    cheap = eps["cheap/fp4"]
    assert (cheap.host_name, cheap.quantization, cheap.context_tokens, cheap.features) == (
        "Cheap", "fp4", 200_000, {"tool_calling": False, "json_schema_output": False},
    )
    assert cheap.data_residency is None and cheap.region is None  # an endpoint says nothing about where data goes
    assert db_session.get(EvidenceSource, cheap.source_evidence_id).uri.endswith("/acme/open-one/endpoints")

    offering = db_session.execute(select(Offering)).scalar_one()
    own = get_current_prices(db_session, offering.id)
    assert {p.amount for p in own.values()} == {0.1, 0.2}  # the listing's price, not an endpoint's
    endpoint_rows = db_session.execute(select(PricePoint).where(PricePoint.deployment_id == eps["pricey/bf16"].id)).scalars().all()
    assert sorted(p.amount for p in endpoint_rows) == [2.0, 4.0]


def test_an_unchanged_rerun_writes_nothing_and_reconfirms(db_session):
    _ingest(db_session, [_listing(endpoints=THREE)])
    sources_before = db_session.scalar(select(func.count()).select_from(EvidenceSource))
    prices_before = db_session.scalar(select(func.count()).select_from(PricePoint))
    first_check = _deployments(db_session)["middle/fp8"].last_verified_at

    summary = _ingest(db_session, [_listing(endpoints=THREE)])

    assert (summary.endpoints_created, summary.endpoint_prices_written, summary.endpoints_retired) == (0, 0, 0)
    assert db_session.scalar(select(func.count()).select_from(PricePoint)) == prices_before
    # one new row: the run's own listing evidence; none for the unchanged endpoints
    assert db_session.scalar(select(func.count()).select_from(EvidenceSource)) == sources_before + 1
    assert _deployments(db_session)["middle/fp8"].last_verified_at >= first_check


def test_an_endpoint_that_disappears_is_retired_and_can_come_back(db_session):
    _ingest(db_session, [_listing(endpoints=THREE)])
    summary = _ingest(db_session, [_listing(endpoints=THREE[1:])])
    assert summary.endpoints_retired == 1
    assert _deployments(db_session)["cheap/fp4"].retired_at is not None

    _ingest(db_session, [_listing(endpoints=None)])  # endpoints not read this run: nothing is retired
    assert _deployments(db_session)["middle/fp8"].retired_at is None

    _ingest(db_session, [_listing(endpoints=THREE)])
    assert _deployments(db_session)["cheap/fp4"].retired_at is None


def test_an_endpoint_price_change_keeps_history(db_session):
    _ingest(db_session, [_listing(endpoints=THREE)])
    changed = [THREE[0], _ep("middle/fp8", 0.6, 1.0), THREE[2]]
    summary = _ingest(db_session, [_listing(endpoints=changed)])
    assert summary.endpoint_prices_written == 1
    middle = _deployments(db_session)["middle/fp8"]
    rows = db_session.execute(
        select(PricePoint).where(PricePoint.deployment_id == middle.id, PricePoint.price_type == "input_token")
    ).scalars().all()
    assert sorted((r.amount, r.effective_to is None) for r in rows) == [(0.5, False), (0.6, True)]


# --- choosing -------------------------------------------------------------------------------


@pytest.fixture()
def listed(db_session):
    _ingest(db_session, [_listing(endpoints=THREE)])
    return db_session.execute(select(Offering)).scalar_one()


def _recommend(client, **constraints):
    resp = client.post("/v1/recommend", json={"task_profile": "structured-extraction@1", "policy": "cost_first", "constraints": constraints})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_the_cheapest_endpoint_that_meets_the_request_is_used(client, listed):
    plain = _recommend(client)["recommendations"][0]
    assert plain["est_cost_per_1k_tasks_usd"] == pytest.approx(0.11)  # cheap/fp4: 500 x $0.1 + 300 x $0.2 per 1M
    assert plain["endpoints"][0]["route"] == "cheap/fp4" and len(plain["endpoints"]) == 3

    tools = _recommend(client, requires=["tool_calling"])["recommendations"][0]
    assert [e["route"] for e in tools["endpoints"]] == ["middle/fp8", "pricey/bf16"]
    assert tools["est_cost_per_1k_tasks_usd"] == pytest.approx(0.55)
    assert tools["connection"]["request_options"] == {"provider": {"order": ["middle/fp8", "pricey/bf16"], "allow_fallbacks": False}}
    assert any("served by endpoint middle/fp8 (Middle, quantization fp8, uptime not published)" in w for w in tools["why"])
    assert tools["pricing_source"]["uri"].endswith("/acme/open-one/endpoints")


def test_no_qualifying_endpoint_excludes_with_a_reason_per_endpoint(client, listed):
    out = _recommend(client, requires=["tool_calling"], max_cost_per_1k_tasks_usd=0.3)
    assert out["recommendations"] == []
    assert out["excluded"][0]["reason"] == (
        "no endpoint meets the request: of its 3 endpoints, 2 over the cost ceiling, 1 without tool_calling"
    )


def test_an_endpoint_too_small_for_the_task_is_skipped(client, db_session):
    small = [_ep("small/fp8", 0.1, 0.1, context=8_000), _ep("big/fp8", 1.0, 1.0)]
    _ingest(db_session, [_listing(endpoints=small)])
    rec = _recommend(client, min_context_tokens=100_000)["recommendations"][0]
    assert [e["route"] for e in rec["endpoints"]] == ["big/fp8"]


@pytest.mark.parametrize("odd", [
    _ep("flex/fp8", 0.01, 0.01, tier="flex"),  # lower priority: not routed to while a standard endpoint exists
    _ep("down/fp8", 0.01, 0.01, status=-2),  # not the normal status
])
def test_tiered_and_abnormal_endpoints_are_not_routed_to(client, db_session, odd):
    _ingest(db_session, [_listing(endpoints=[odd, _ep("std/fp8", 1.0, 1.0)])])
    rec = _recommend(client)["recommendations"][0]
    assert [e["route"] for e in rec["endpoints"]] == ["std/fp8"]


def test_a_listing_with_only_tiered_endpoints_still_routes(client, db_session):
    _ingest(db_session, [_listing(endpoints=[_ep("only/flex", 0.2, 0.2, tier="flex")])])
    rec = _recommend(client)["recommendations"][0]
    assert rec["endpoints"][0]["route"] == "only/flex" and rec["endpoints"][0]["service_tier"] == "flex"


def test_an_offering_whose_endpoints_cannot_take_requests_is_excluded(client, db_session):
    _ingest(db_session, [
        _listing("acme/down", endpoints=[_ep("a/fp8", 0.1, 0.1, status=-2), _ep("b/fp8", 0.1, 0.1, status=-5)]),
        _listing("acme/gone", endpoints=[_ep("c/fp8", 0.1, 0.1)]),
    ])
    _ingest(db_session, [
        _listing("acme/down", endpoints=[_ep("a/fp8", 0.1, 0.1, status=-2), _ep("b/fp8", 0.1, 0.1, status=-5)]),
        _listing("acme/gone", endpoints=[]),  # the listing is still there, served by no one
    ])
    out = _recommend(client)
    assert out["recommendations"] == []
    reasons = sorted(e["reason"] for e in out["excluded"])
    assert reasons == [
        "no endpoint available: of its 1 endpoints, 1 no longer listed",
        "no endpoint available: of its 2 endpoints, 1 with status -5 (not the normal 0), 1 with status -2 (not the normal 0)",
    ]


def test_a_retired_endpoint_is_never_routed_to(client, db_session):
    _ingest(db_session, [_listing(endpoints=THREE)])
    _ingest(db_session, [_listing(endpoints=THREE[1:])])
    rec = _recommend(client)["recommendations"][0]
    assert "cheap/fp4" not in [e["route"] for e in rec["endpoints"]]


def test_without_endpoint_data_the_listing_is_used_as_before(client, db_session):
    _ingest(db_session, [_listing(endpoints=None)])
    rec = _recommend(client)["recommendations"][0]
    assert rec["endpoints"] == [] and rec["connection"]["request_options"] is None
    assert rec["est_cost_per_1k_tasks_usd"] == pytest.approx(0.11)


def test_select_reports_endpoints_too(client, listed):
    resp = client.post("/v1/select", json={"requirements": {"capabilities": ["tool_calling"]}})
    assert resp.status_code == 200, resp.text
    cand = resp.json()["candidates"][0]
    assert [e["route"] for e in cand["endpoints"]] == ["middle/fp8", "pricey/bf16"]
    assert cand["cost"]["per_task_usd"] == pytest.approx(0.00055)
    assert cand["connection"]["request_options"]["provider"]["order"][0] == "middle/fp8"


def test_offering_detail_lists_its_endpoints(client, listed, db_session):
    _ingest(db_session, [_listing(endpoints=THREE[1:])])
    detail = client.get(f"/v1/offerings/{listed.id}").json()
    assert [e["route"] for e in detail["endpoints"]] == ["middle/fp8", "pricey/bf16"]
    assert detail["retired_endpoints"] == 1
    middle = detail["endpoints"][0]
    assert (middle["input_per_1m_usd"], middle["output_per_1m_usd"], middle["quantization"]) == (0.5, 1.0, "fp8")
    assert middle["source"]["origin"] == "provider_declared"
