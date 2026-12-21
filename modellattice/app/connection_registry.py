"""Hand-maintained, stable per-provider API connection facts: base URL,
auth scheme, docs link. NOT a measured/evidenced attribute like pricing
or governance - a provider's API base URL is stable integration
knowledge, the same category of hand-maintained constant as
app/attribute_registry.py::RANKABLE_DIMENSIONS, not something a
connector should scrape or an EvidenceSource should back.

**Connection info, never a proxy - a deliberate product decision.**
ModelLattice tells a caller HOW to call a provider directly (base URL +
the exact model id + the auth scheme that provider expects), using the
CALLER'S OWN credentials. It never holds a caller's key, never makes the
call on their behalf, and never meters/bills third-party usage - that
would be a fundamentally different product (a production LLM gateway
like OpenRouter/Portkey/Helicone), which this project has no tenant or
billing infrastructure for and is explicitly out of scope. This mirrors
exactly how app/evals/model_client.py already behaves: ModelLattice's
OWN OPENROUTER_API_KEY is used ONLY for ModelLattice's own internal,
budget-capped evaluation runs - never on an external caller's behalf.

Coverage is intentionally only as wide as this map: an offering whose
provider isn't listed here gets no `connection` block in any response,
never a guessed URL.
"""
import dataclasses

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.services.variants import is_batch_slug


@dataclasses.dataclass(frozen=True)
class ConnectionInfo:
    api_base_url: str
    auth_scheme: str
    docs_url: str


CONNECTION_INFO: dict[str, ConnectionInfo] = {
    "OpenRouter": ConnectionInfo(
        api_base_url="https://openrouter.ai/api/v1",
        auth_scheme="Bearer token in the Authorization header (your own OpenRouter API key)",
        docs_url="https://openrouter.ai/docs",
    ),
    "OpenAI": ConnectionInfo(
        api_base_url="https://api.openai.com/v1",
        auth_scheme="Bearer token in the Authorization header (your own OpenAI API key)",
        docs_url="https://platform.openai.com/docs/api-reference",
    ),
    "Anthropic": ConnectionInfo(
        api_base_url="https://api.anthropic.com/v1",
        auth_scheme="x-api-key header plus anthropic-version header (your own Anthropic API key)",
        docs_url="https://docs.anthropic.com/en/api/getting-started",
    ),
    "Google": ConnectionInfo(
        api_base_url="https://generativelanguage.googleapis.com/v1beta",
        auth_scheme="x-goog-api-key header, or ?key= query parameter (your own Google AI API key)",
        docs_url="https://ai.google.dev/gemini-api/docs",
    ),
}


def connection_info_for(provider_name: str) -> ConnectionInfo | None:
    return CONNECTION_INFO.get(provider_name)


@dataclasses.dataclass(frozen=True)
class RegionalService:
    """The service a provider runs in a region the caller chooses, when it
    is a different service from the one in CONNECTION_INFO. Residency
    evidence is about THIS service; price and training-policy evidence is
    about the general one."""

    name: str
    general_service: str
    auth_scheme: str
    docs_url: str

    def base_url(self, region: str) -> str:
        # Google's documented hosts: the "us" and "eu" multi-regions have
        # their own form, every other region is a host prefix.
        host = f"aiplatform.{region}.rep.googleapis.com" if region in ("us", "eu") else f"{region}-aiplatform.googleapis.com"
        return f"https://{host}/v1/projects/YOUR_PROJECT_ID/locations/{region}/publishers/google"


REGIONAL_SERVICES: dict[str, RegionalService] = {
    # app/connectors/google_deployment.py reads Vertex AI's region table. The
    # Gemini API address in CONNECTION_INFO has no region in it at all.
    "Google": RegionalService(
        name="Vertex AI", general_service="Gemini API",
        auth_scheme="Bearer token in the Authorization header (a Google Cloud access token for your own project, not a Gemini API key)",
        docs_url="https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/locations",
    ),
}


# What OpenRouter calls a provider's own API when it lists that API among a
# model's endpoints. A direct offering (the provider's own API, from the
# pricing readers) has no endpoint list of its own, so the features OpenRouter
# lists for that endpoint are the evidence of what it supports. Google's
# pricing reader covers AI Studio (the Gemini API); the endpoint OpenRouter
# names "Google" is Vertex AI, a different service.
OWN_API_HOST_ON_OPENROUTER: dict[str, str] = {
    "OpenAI": "OpenAI",
    "Anthropic": "Anthropic",
    "Google": "Google AI Studio",
}


# Hosts whose API lets a caller choose which of a listing's endpoints serves
# a request: what to add to the request body. OpenRouter documents an
# endpoint's tag as a valid `provider.order` entry; without fallbacks the
# request never reaches an endpoint that wasn't checked.
ENDPOINT_ROUTING = {
    "OpenRouter": lambda routes: {"provider": {"order": routes, "allow_fallbacks": False}},
}
MAX_ROUTED_ENDPOINTS = 5


def connection_for(
    provider_name: str, provider_model_name: str, residency_regions: list[str] | None = None,
    routes: list[str] | None = None,
) -> dict | None:
    """The `connection` block for one offering - the only place that builds
    it, for REST, MCP and the dashboard. Pass `residency_regions` when the
    caller asked for data residency: the answer is then a regional address
    or None, never the general one, which doesn't keep data in a region.
    Pass `routes` (endpoint tags, best first) to keep the request on the
    endpoints that were checked: `request_options` then holds what to add
    to the request body, for at most MAX_ROUTED_ENDPOINTS of them."""
    if is_batch_slug(provider_model_name):
        return None
    if residency_regions is not None:
        service = REGIONAL_SERVICES.get(provider_name)
        if service is None or not residency_regions:
            return None
        urls = {region: service.base_url(region) for region in residency_regions}
        return {
            "api_base_url": next(iter(urls.values())), "model_id": provider_model_name,
            "auth_scheme": service.auth_scheme, "docs_url": service.docs_url, "region_base_urls": urls,
        }
    info = connection_info_for(provider_name)
    if info is None:
        return None
    out = {
        "api_base_url": info.api_base_url, "model_id": provider_model_name,
        "auth_scheme": info.auth_scheme, "docs_url": info.docs_url,
    }
    if routes and provider_name in ENDPOINT_ROUTING:
        out["request_options"] = ENDPOINT_ROUTING[provider_name](list(routes)[:MAX_ROUTED_ENDPOINTS])
    return out


def seed_provider_urls(db: Session) -> int:
    """Writes CONNECTION_INFO into the matching Provider.urls (that
    column already exists and is unused anywhere else in this codebase)
    so this fact is inspectable in the database like everything else,
    not hidden in code. Idempotent - safe to call repeatedly; always
    overwrites with the map's current values. Returns the count of
    providers actually on file that got updated."""
    from app.models.catalog import Provider

    updated = 0
    for name, info in CONNECTION_INFO.items():
        provider = db.execute(select(Provider).where(Provider.name == name)).scalar_one_or_none()
        if provider is None:
            continue
        provider.urls = {
            **(provider.urls or {}),
            "api_base_url": info.api_base_url, "auth_scheme": info.auth_scheme, "docs_url": info.docs_url,
        }
        updated += 1
    db.commit()
    return updated
