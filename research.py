
import os
import re

import httpx


TAVILY_API_URL = "https://api.tavily.com/search"
MAX_RESULTS = 5
MAX_SNIPPET_LENGTH = 1500

DOMAIN_PATTERN = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$",
    re.IGNORECASE
)


# Tool definition provided to Qwen3 through LM Studio.
WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the internet for factual information, academic research, "
            "historical documents, political developments and current events. "
            "Use this when research or source verification is needed. "
            "Optionally restrict results to specific website domains."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query."
                },
                "domains": {
                    "type": "array",
                    "items": {
                        "type": "string"
                    },
                    "description": (
                        "Optional list of website domains to search, "
                        "such as marxist.ca or statcan.gc.ca."
                    ),
                    "maxItems": 8
                }
            },
            "required": ["query"],
            "additionalProperties": False
        }
    }
}


async def web_search(query, domains=None):
    """
    Search the internet through the Tavily Search API.

    Returns structured search results for the language model.
    """

    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise RuntimeError(
            "TAVILY_API_KEY is missing from the environment."
        )

    # Validate query.
    if not isinstance(query, str):
        raise ValueError("Search query must be a string.")

    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    if len(query) > 500:
        raise ValueError("Search query is too long.")

    # Validate optional domain restrictions.
    if domains is None:
        domains = []

    if not isinstance(domains, list):
        raise ValueError("Domains must be provided as a list.")

    if len(domains) > 8:
        raise ValueError("A maximum of 8 domains is permitted.")

    validated_domains = []

    for domain in domains:

        if not isinstance(domain, str):
            raise ValueError("Invalid domain.")

        domain = domain.strip().lower()

        if domain.startswith("www."):
            domain = domain[4:]

        if not DOMAIN_PATTERN.fullmatch(domain):
            raise ValueError(f"Invalid domain: {domain}")

        validated_domains.append(domain)

    # Construct the Tavily request.
    payload = {
        "query": query,
        "search_depth": "basic",
        "topic": "general",
        "max_results": MAX_RESULTS,
        "include_answer": False,
        "include_raw_content": False,
        "include_published_date": True,
        "include_domains": validated_domains
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # Make asynchronous API request.
    async with httpx.AsyncClient(timeout=30.0) as client:

        response = await client.post(
            TAVILY_API_URL,
            json=payload,
            headers=headers
        )

        if response.status_code == 401:
            raise RuntimeError(
                "Tavily rejected the API key. Check your configuration."
            )

        if response.status_code == 429:
            raise RuntimeError(
                "Tavily rate limit reached. Try again later."
            )

        response.raise_for_status()

        data = response.json()

    # Normalize results to reduce unnecessary context consumption.
    results = []

    for item in data.get("results", [])[:MAX_RESULTS]:

        results.append({
            "title": item.get("title", "Untitled"),
            "url": item.get("url", ""),
            "published_date": item.get("published_date"),
            "score": item.get("score"),
            "snippet": (
                item.get("content", "")[:MAX_SNIPPET_LENGTH]
            )
        })

    return {
        "query": query,
        "result_count": len(results),
        "results": results
    }
