"""
Free-tier company research search via Tavily — built specifically for AI
agents (structured, relevance-scored results, not raw HTML to scrape).
Tavily's free tier (1,000 searches/month, no credit card) is permanent,
not a trial. Get a key at https://tavily.com

Wrapped with retries + graceful degradation: if Tavily is unreachable or
the key is missing, callers get [] back and the Company Researcher agent
falls back to a generic (but still functional) interview structure.
"""
from tavily import TavilyClient
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.logging_config import get_logger

logger = get_logger(__name__)

_client: TavilyClient | None = None


def _get_client() -> TavilyClient:
    global _client
    if _client is None:
        settings = get_settings()
        if not settings.TAVILY_API_KEY:
            raise RuntimeError("TAVILY_API_KEY is not configured")
        _client = TavilyClient(api_key=settings.TAVILY_API_KEY)
    return _client


@retry(reraise=True, stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=4))
def _search(query: str, max_results: int) -> list[dict]:
    client = _get_client()
    response = client.search(query=query, max_results=max_results, search_depth="basic")
    return response.get("results", [])


def search_company_info(company_name: str, max_results: int = 5) -> list[dict]:
    """
    Runs targeted queries covering interview experience, process, and
    culture/values. Returns a deduped list of {title, url, content} dicts.
    Never raises — logs and returns [] on failure so the calling agent can
    degrade gracefully instead of crashing the graph.
    """
    queries = [
        f"{company_name} interview questions candidate experience",
        f"{company_name} interview process rounds format",
        f"{company_name} company culture engineering values",
    ]
    results, seen_urls = [], set()
    for q in queries:
        try:
            hits = _search(q, max_results=max_results)
        except Exception as e:  # noqa: BLE001
            logger.warning("tavily_search_failed", query=q, error=str(e))
            continue
        for h in hits:
            url = h.get("url")
            if url and url not in seen_urls:
                seen_urls.add(url)
                results.append({"title": h.get("title", ""), "url": url, "body": h.get("content", "")})
    return results
