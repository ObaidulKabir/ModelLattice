"""OpenRouter connector: a real, public, keyless data source.

OpenRouter's /api/v1/models endpoint requires no API key and lists several
hundred models across most major developers with live pricing - a
genuinely useful week-2 connector with no credentials to manage. It is a
HOST provider in our model (Offering.provider_id), while the underlying
model's developer (OpenAI, Anthropic, Google, ...) is resolved separately
from the id prefix (Model.developer_id). See v0.1 Glossary: Model vs
Offering vs Deployment.

Per-provider endpoints: one listing is often served by several companies
(one model had 63), each with its own price, limits, quantization and tool
support. `fetch_raw` also reads each listing's endpoints API
(ENDPOINTS_URL, keyless, one request per listing, 8 at a time) and
`ingest()` stores every endpoint as an endpoint Deployment of the listing's
Offering, with its own prices. A listing whose endpoints couldn't be read
keeps the endpoints already on file.

Caveats this connector is honest about rather than guessing:
- No region or residency is published for an endpoint (a tag such as
  "wafer/us" is a name, not evidence of where data is processed), so
  endpoint Deployments never set data_residency.
- No training-data policy is published here, so `no_training_on_inputs`
  is left unset (unknown), never defaulted to False or True.
- `supported_parameters` reflects what OpenRouter's own API surface
  accepts, which is a reasonable proxy for tool-calling / structured
  output support but is evidence about the OFFERING, not a universal
  claim about the underlying model via every other host.

Also extracts real third-party relative capability scores bundled in
OpenRouter's own catalog response under `benchmarks.artificial_analysis`
- `intelligence_index`, `coding_index`, `agentic_index` - confirmed
present on 209 of 468 live catalog entries (45%). These populate UMIM
dimensions D03 (reasoning), D04 (task competency) and D06 (agentic
capability), none of which had any real evidence before. `ingest()`
(app/connectors/base.py) attributes them to a separate THIRD_PARTY
EvidenceSource, since Artificial Analysis - not OpenRouter itself, and
not the model's own developer - produced them.
"""
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor

import httpx

from app.connectors.base import DOMAIN_INDEX_KEYS, RawEndpoint, RawOffering
from app.connectors.developer_map import resolve_developer_name
from app.models.types import PriceType
from app.services.variants import is_batch_slug

MODELS_URL = "https://openrouter.ai/api/v1/models"
ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/{listing}/endpoints"
_ENDPOINT_WORKERS = 8
_HEADERS = {"User-Agent": "modellattice-connector/0.1"}

# OpenRouter's `name` field appends a parenthetical for a commercial-tier
# variant of the SAME underlying model - e.g. id "openai/gpt-6.1-terra" vs
# "openai/gpt-6.1-terra:batch" (86 of 468 catalog entries) or "...:free"
# (14 of 468). Confirmed against the live catalog: these are the only two
# suffixes that appear, both as an id ":suffix" and a name "(suffix)".
# Left unstripped, they create a second, spurious Model row for what is
# really just another Offering of the same model (v0.1 Glossary:
# Model vs Offering) - found and fixed after noticing OpenRouter's
# free/paid pairs (e.g. liquid/lfm-3-1.7b and liquid/lfm-3-1.7b:free) had
# resolved to two different Model rows instead of one Model, two Offerings.
_TIER_SUFFIX_RE = re.compile(r"\s*\((?:free|batch)\)\s*$", re.IGNORECASE)


def _strip_tier_suffix(label: str) -> str:
    return _TIER_SUFFIX_RE.sub("", label).strip()


def _to_float(value: str | None) -> float | None:
    """OpenRouter reports "0" as a deliberate, published free-tier price
    (confirmed on *:free model ids), not a missing value - so 0.0 is kept
    as real evidence of a $0 price, and only a genuinely absent/unparseable
    field is treated as unknown."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# OpenRouter's pricing object, by its documentation
# (https://openrouter.ai/docs/api-reference/models/get-models): these are per
# token, or per request / per web search. `image` and `image_output` are left
# out: documented as per image, but published at the per-token prompt rate.
_PER_TOKEN_PRICES = {
    "input_cache_read": PriceType.CACHED_INPUT_TOKEN.value,
    "input_cache_write": PriceType.CACHE_WRITE_TOKEN.value,  # the default (5-minute) cache
    "internal_reasoning": PriceType.REASONING_TOKEN.value,
    "audio": PriceType.AUDIO_INPUT_TOKEN.value,
    "audio_output": PriceType.AUDIO_OUTPUT_TOKEN.value,
}
_PER_UNIT_PRICES = {"request": PriceType.REQUEST.value, "web_search": PriceType.WEB_SEARCH.value}
# Prices an override entry can carry; every other key is a condition.
_OVERRIDE_PRICES = {
    "prompt": PriceType.INPUT_TOKEN.value, "completion": PriceType.OUTPUT_TOKEN.value,
    "input_cache_read": PriceType.CACHED_INPUT_TOKEN.value, "input_cache_write": PriceType.CACHE_WRITE_TOKEN.value,
    "audio": PriceType.AUDIO_INPUT_TOKEN.value,
}
_OVERRIDE_PRICE_KEYS = set(_OVERRIDE_PRICES) | {"input_audio_cache", "input_cache_write_1h"}


def parse_pricing(pricing: dict) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    """(extra prices, long-context tiers) from a pricing object. Amounts per
    1M tokens, or per request / search. A zero or negative price is left
    out. Only overrides whose one condition is min_prompt_tokens become
    tiers: time-of-day prices and conditions this code doesn't know are
    skipped, as OpenRouter asks."""
    extra: dict[str, float] = {}
    for key, price_type in (*_PER_TOKEN_PRICES.items(), *_PER_UNIT_PRICES.items()):
        value = _to_float(pricing.get(key))
        if value is not None and value > 0:
            extra[price_type] = value * 1_000_000 if key in _PER_TOKEN_PRICES else value
    tiers: dict[int, dict[str, float]] = {}
    for entry in pricing.get("overrides") or []:
        if not isinstance(entry, dict) or set(entry) - _OVERRIDE_PRICE_KEYS != {"min_prompt_tokens"}:
            continue
        threshold = entry["min_prompt_tokens"]
        if not isinstance(threshold, int) or isinstance(threshold, bool) or threshold <= 0:
            continue
        for key, price_type in _OVERRIDE_PRICES.items():
            value = _to_float(entry.get(key))
            if value is not None and value > 0:
                tiers.setdefault(threshold, {})[price_type] = value * 1_000_000
    return extra, tiers


def _to_int(value) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def _percent(value) -> float | None:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 100
    return float(value) if ok else None


def parse_endpoints(payload: dict) -> list[RawEndpoint] | None:
    """One listing's endpoints, or None if the response isn't the expected
    shape (then the endpoints on file are kept, not retired)."""
    data = payload.get("data") if isinstance(payload, dict) else None
    endpoints = data.get("endpoints") if isinstance(data, dict) else None
    if not isinstance(endpoints, list):
        return None
    out: dict[str, RawEndpoint] = {}
    for e in endpoints:
        route = e.get("tag") if isinstance(e, dict) else None
        if not route or route in out:
            continue
        params = set(e.get("supported_parameters") or [])
        pricing = e.get("pricing") or {}
        extra, tiers = parse_pricing(pricing)
        quantization = e.get("quantization")
        out[route] = RawEndpoint(
            route=route,
            host_name=e.get("provider_name") or route.split("/")[0],
            quantization=None if quantization in (None, "", "unknown") else str(quantization),
            service_tier=e.get("service_tier") or None,
            status=e.get("status") if isinstance(e.get("status"), int) else None,
            context_tokens=_to_int(e.get("context_length")),
            max_output_tokens=_to_int(e.get("max_completion_tokens")),
            supports_tool_calling="tools" in params,
            supports_json_schema_output=bool({"response_format", "structured_outputs"} & params),
            price_input_per_token_usd=_to_float(pricing.get("prompt")),
            price_output_per_token_usd=_to_float(pricing.get("completion")),
            # Only the day's figure is kept: the connector runs every few hours,
            # so the 5- and 30-minute ones would be stale whenever they're read.
            uptime_1d=_percent(e.get("uptime_last_1d")),
            extra_prices=extra,
            price_tiers=tiers,
        )
    return list(out.values())


def fetch_endpoints(listing: str, timeout: float = 20.0) -> list[RawEndpoint] | None:
    try:
        resp = httpx.get(ENDPOINTS_URL.format(listing=listing), timeout=timeout, headers=_HEADERS)
        resp.raise_for_status()
        return parse_endpoints(json.loads(resp.text))
    except (httpx.HTTPError, ValueError):
        return None


def fetch_raw(timeout: float = 20.0, with_endpoints: bool = True) -> tuple[list[RawOffering], str, str]:
    """Returns (items, raw_response_text, content_sha256) so the caller can
    record real evidence provenance (v0.1 Section 3, evidence before
    assertion). Each item's `endpoints` is filled in unless the listing is
    batch-only or its endpoints couldn't be read (None)."""
    resp = httpx.get(MODELS_URL, timeout=timeout, headers=_HEADERS)
    resp.raise_for_status()
    raw_text = resp.text
    content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    payload = json.loads(raw_text)

    items: list[RawOffering] = []
    for m in payload.get("data", []):
        model_id = m.get("id")
        if not model_id or "/" not in model_id:
            continue
        prefix, _, _slug = model_id.partition("/")
        developer_name = resolve_developer_name(prefix)

        name = m.get("name") or model_id
        _, sep, label = name.partition(": ")
        model_family = _strip_tier_suffix(label if sep else name) or model_id

        arch = m.get("architecture") or {}
        input_modalities = arch.get("input_modalities") or []
        output_modalities = arch.get("output_modalities") or []
        supported_params = set(m.get("supported_parameters") or [])

        top_provider = m.get("top_provider") or {}
        context_length = top_provider.get("context_length") or m.get("context_length")

        pricing = m.get("pricing") or {}
        extra_prices, price_tiers = parse_pricing(pricing)
        aa = (m.get("benchmarks") or {}).get("artificial_analysis") or {}

        items.append(
            RawOffering(
                developer_name=developer_name,
                model_family=model_family,
                model_version=None,
                provider_model_name=model_id,
                modalities=input_modalities,
                context_length=int(context_length) if context_length else None,
                supports_tool_calling="tools" in supported_params,
                supports_json_schema_output=bool(
                    {"response_format", "structured_outputs"} & supported_params
                ),
                supports_vision_input="image" in input_modalities,
                supports_audio_input="audio" in input_modalities,
                supports_audio_output="audio" in output_modalities,
                supports_video_input="video" in input_modalities,
                price_input_per_token_usd=_to_float(pricing.get("prompt")),
                price_output_per_token_usd=_to_float(pricing.get("completion")),
                intelligence_index=aa.get("intelligence_index"),
                coding_index=aa.get("coding_index"),
                agentic_index=aa.get("agentic_index"),
                domain_indexes={k: float(aa[k]) for k in DOMAIN_INDEX_KEYS if isinstance(aa.get(k), (int, float))},
                output_modalities=output_modalities or None,
                extra_prices=extra_prices,
                price_tiers=price_tiers,
            )
        )
    if with_endpoints:
        wanted = [i for i in items if not is_batch_slug(i.provider_model_name)]
        with ThreadPoolExecutor(max_workers=_ENDPOINT_WORKERS) as pool:
            for item, endpoints in zip(wanted, pool.map(lambda i: fetch_endpoints(i.provider_model_name, timeout), wanted)):
                item.endpoints = endpoints
                item.endpoints_source_uri = ENDPOINTS_URL.format(listing=item.provider_model_name)
    return items, raw_text, content_hash
