"""
Self-hosted Weaviate cache for company research (see docker-compose.yml for
the `weaviate` service). Self-hosted Weaviate is Apache-2.0 open source —
permanently free, unlike Weaviate Cloud's 14-day trial sandbox.

Used as a pure key/value-style cache here (no semantic search needed — we
look up by exact company name), so the collection is created with
vectorizer disabled to avoid requiring any embedding-model API key.

Connection failures degrade gracefully: every function catches broadly and
returns None/no-ops with a warning log, so a Weaviate outage never takes
down an interview session — it just means company research runs fresh
every time instead of hitting the cache.
"""
import time

import weaviate
from weaviate.classes.config import Configure, DataType, Property
from weaviate.util import generate_uuid5

from app.config import get_settings
from app.logging_config import get_logger

logger = get_logger(__name__)

_COLLECTION_NAME = "CompanyResearch"
_CACHE_TTL_SECONDS = 60 * 60 * 24 * 7  # 1 week

_client: "weaviate.WeaviateClient | None" = None


def _get_client():
    global _client
    if _client is None or not _client.is_connected():
        settings = get_settings()
        _client = weaviate.connect_to_local(host=settings.WEAVIATE_HOST, port=settings.WEAVIATE_PORT)
        _ensure_collection(_client)
    return _client


def _ensure_collection(client) -> None:
    if not client.collections.exists(_COLLECTION_NAME):
        client.collections.create(
            _COLLECTION_NAME,
            vectorizer_config=Configure.Vectorizer.none(),
            properties=[
                Property(name="company", data_type=DataType.TEXT),
                Property(name="research_json", data_type=DataType.TEXT),
                Property(name="cached_at", data_type=DataType.NUMBER),
            ],
        )


def get_cached_research(company_name: str) -> str | None:
    key = company_name.lower().strip()
    try:
        client = _get_client()
        collection = client.collections.get(_COLLECTION_NAME)
        uuid = generate_uuid5(key)
        obj = collection.query.fetch_object_by_id(uuid)
        if obj is None:
            return None
        cached_at = obj.properties.get("cached_at", 0)
        if time.time() - cached_at > _CACHE_TTL_SECONDS:
            return None
        return obj.properties.get("research_json")
    except Exception as e:  # noqa: BLE001
        logger.warning("weaviate_read_failed", error=str(e))
        return None


def cache_research(company_name: str, research_text: str) -> None:
    key = company_name.lower().strip()
    try:
        client = _get_client()
        collection = client.collections.get(_COLLECTION_NAME)
        uuid = generate_uuid5(key)
        properties = {"company": key, "research_json": research_text, "cached_at": time.time()}
        if collection.data.exists(uuid):
            collection.data.replace(uuid=uuid, properties=properties)
        else:
            collection.data.insert(uuid=uuid, properties=properties)
    except Exception as e:  # noqa: BLE001
        logger.warning("weaviate_write_failed", error=str(e))


def is_reachable() -> bool:
    """Unlike get/cache_research, this does NOT swallow errors — used only by /health."""
    try:
        client = _get_client()
        return client.is_ready()
    except Exception:  # noqa: BLE001
        return False


def close() -> None:
    global _client
    if _client is not None:
        try:
            _client.close()
        except Exception:  # noqa: BLE001
            pass
        _client = None
