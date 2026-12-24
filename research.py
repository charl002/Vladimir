
import os
import re
import ipaddress
from urllib.parse import urlsplit

import httpx


# =============================================
# TAVILY CONFIGURATION
# =============================================

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"

MAX_RESULTS = 5
MAX_SNIPPET_LENGTH = 1200
MAX_WEBPAGE_CHARS = 40000

API_TIMEOUT = 45.0


# =============================================
# TOOL DEFINITIONS FOR QWEN3
# =============================================

WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the internet for information, historical documents, "
            "academic research, political developments and current events. "
            "Use this to discover relevant articles and source URLs. "
            "Search results are excerpts, not complete articles. "
            "Use read_webpage to examine the actual content of relevant pages."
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
                        "Optional website domains, such as "
                        "marxist.ca, marxists.org or statcan.gc.ca."
                    ),
                    "maxItems": 8
                }
            },
            "required": ["query"],
            "additionalProperties": False
        }
    }
}


READ_WEBPAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_webpage",
        "description": (
            "Retrieve and read the extracted Markdown content of a webpage. "
            "Use this after web_search discovers a relevant article, "
            "or when the user supplies a URL. "
            "Use this before making detailed claims about an article. "
            "The extracted content may be incomplete or truncated."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The complete URL of the webpage."
                }
            },
            "required": ["url"],
            "additionalProperties": False
        }
    }
}


RESEARCH_TOOLS = [
    WEB_SEARCH_TOOL,
    READ_WEBPAGE_TOOL
]


# =============================================
# API CONFIGURATION
# =============================================

def get_api_key():

    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise RuntimeError(
            "TAVILY_API_KEY is missing from the environment."
        )

    return api_key


async def tavily_request(endpoint, payload):

    headers = {
        "Authorization": f"Bearer {get_api_key()}",
        "Content-Type": "application/json"
    }

    try:

        async with httpx.AsyncClient(
            timeout=API_TIMEOUT
        ) as client:

            response = await client.post(
                endpoint,
                json=payload,
                headers=headers
            )

            if response.status_code == 401:
                raise RuntimeError(
                    "Tavily rejected the API key."
                )

            if response.status_code == 429:
                raise RuntimeError(
                    "Tavily rate limit reached."
                )

            response.raise_for_status()

            return response.json()

    except httpx.TimeoutException as error:

        raise RuntimeError(
            "Tavily request timed out."
        ) from error

    except httpx.RequestError as error:

        raise RuntimeError(
            f"Could not connect to Tavily: {error}"
        ) from error

    except httpx.HTTPStatusError as error:

        raise RuntimeError(
            f"Tavily returned HTTP {error.response.status_code}."
        ) from error

    except ValueError as error:

        raise RuntimeError(
            "Tavily returned an invalid JSON response."
        ) from error


# =============================================
# INPUT VALIDATION
# =============================================

def validate_search_query(query):

    if not isinstance(query, str):
        raise ValueError("Search query must be a string.")

    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    if len(query) > 500:
        raise ValueError("Search query is too long.")

    return query


def validate_domains(domains):

    if domains is None:
        return []

    if not isinstance(domains, list):
        raise ValueError("Domains must be a list.")

    if len(domains) > 8:
        raise ValueError("Maximum of 8 domains permitted.")

    validated = []

    for domain in domains:

        if not isinstance(domain, str):
            raise ValueError("Invalid domain.")

        domain = domain.strip().lower()

        if domain.startswith("www."):
            domain = domain[4:]

        if not re.fullmatch(
            r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}",
            domain
        ):
            raise ValueError(f"Invalid domain: {domain}")

        validated.append(domain)

    return validated


def validate_webpage_url(url):

    if not isinstance(url, str):
        raise ValueError("URL must be a string.")

    url = url.strip()

    if not url or len(url) > 2048:
        raise ValueError("Invalid URL.")

    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port

    except ValueError as error:
        raise ValueError("Malformed URL.") from error

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are permitted.")

    if not hostname:
        raise ValueError("URL must contain a hostname.")

    if parsed.username or parsed.password:
        raise ValueError("URLs containing credentials are not permitted.")

    if port not in (None, 80, 443):
        raise ValueError("Non-standard URL ports are not permitted.")

    hostname = hostname.lower()

    if hostname in ("localhost", "localhost.localdomain"):
        raise ValueError("Local URLs are not permitted.")

    if hostname.endswith((".local", ".internal")):
        raise ValueError("Internal network URLs are not permitted.")

    try:
        address = ipaddress.ip_address(hostname)

    except ValueError:
        # Normal public domain name.
        pass

    else:
        if not address.is_global:
            raise ValueError(
                "Private or non-public IP addresses are not permitted."
            )

    return url


# =============================================
# WEB SEARCH
# =============================================

async def web_search(query, domains=None):

    query = validate_search_query(query)
    domains = validate_domains(domains)

    print(
        f"[TAVILY] Searching: {query}",
        flush=True
    )

    if domains:
        print(
            f"[TAVILY] Domain restrictions: {domains}",
            flush=True
        )

    payload = {
        "query": query,
        "search_depth": "basic",
        "topic": "general",
        "max_results": MAX_RESULTS,
        "include_answer": False,
        "include_raw_content": False,
        "include_published_date": True,
        "include_domains": domains
    }

    data = await tavily_request(
        TAVILY_SEARCH_URL,
        payload
    )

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

    print(
        f"[TAVILY] Search returned {len(results)} results.",
        flush=True
    )

    return {
        "query": query,
        "result_count": len(results),
        "results": results
    }


# =============================================
# WEBPAGE EXTRACTION
# =============================================

def get_page_title(content):

    for line in content.splitlines():

        line = line.strip()

        match = re.match(
            r"^#{1,3}\s+(.+)$",
            line
        )

        if match:
            return match.group(1).strip()

    return None


async def read_webpage(url):

    url = validate_webpage_url(url)

    print(
        f"[TAVILY] Extracting webpage: {url}",
        flush=True
    )

    payload = {
        "urls": [url],
        "extract_depth": "basic",
        "format": "markdown",
        "include_images": False,
        "include_favicon": False,
        "include_published_date": True,
        "timeout": 40
    }

    data = await tavily_request(
        TAVILY_EXTRACT_URL,
        payload
    )

    results = data.get("results", [])
    failures = data.get("failed_results", [])

    # HTTP 200 does not guarantee successful extraction.

    if not results:

        error_message = (
            "Tavily could not extract the webpage."
        )

        if failures:
            error_message = failures[0].get(
                "error",
                error_message
            )

        print(
            f"[TAVILY] Extraction failed: {error_message}",
            flush=True
        )

        return {
            "ok": False,
            "url": url,
            "error": error_message,
            "content": ""
        }

    # Find the corresponding result.

    page = next(
        (
            item for item in results
            if item.get("url", "").rstrip("/") == url.rstrip("/")
        ),
        results[0]
    )

    raw_content = page.get("raw_content") or ""

    if not raw_content.strip():

        return {
            "ok": False,
            "url": url,
            "error": (
                "The webpage was retrieved but contained no extractable text."
            ),
            "content": ""
        }

    title = (
        page.get("title")
        or get_page_title(raw_content)
    )

    original_length = len(raw_content)

    truncated = original_length > MAX_WEBPAGE_CHARS

    content = raw_content[:MAX_WEBPAGE_CHARS]

    if truncated:
        content += (
            "\n\n[Content truncated by Vladimir to fit "
            "the model's context window.]"
        )

    print(
        f"[TAVILY] Extraction successful. "
        f"Characters: {original_length}. "
        f"Truncated: {truncated}",
        flush=True
    )

    return {
        "ok": True,
        "url": page.get("url", url),
        "title": title,
        "published_date": page.get("published_date"),
        "content": content,
        "content_length": original_length,
        "truncated": truncated,
        "format": "markdown",
        "note": (
            "This is Tavily's extracted Markdown representation. "
            "It may omit inaccessible or non-text content."
        )
    }
