

import requests
import os

from bs4 import BeautifulSoup
from ddgs import DDGS

try:
    from googlesearch import search as _google_search
except Exception:
    _google_search = None
from typing import List, Dict, Any, Optional, Union
import numpy as np
import json

def search_exa(query:str,
               api_key:str = None,
               top_k = 5,
               search_type = "auto",
               **kwargs):
    """Search using Exa - the fastest and most accurate web search API for AI."""
    from exa_py import Exa
    if api_key is None:
        api_key = os.environ.get('EXA_API_KEY')
    exa = Exa(api_key)
    exa.headers["x-exa-integration"] = "npcpy"

    results = exa.search_and_contents(
        query,
        type=search_type,
        num_results=top_k,
        text=True
    )
    return results.results[0:top_k]

def search_searxng(query: str, num_results: int = 5, instance_url: str = None):
    """Search using SearXNG public instances."""
    instances = [instance_url] if instance_url else [
        os.environ.get('SEARXNG_URL'),
        'https://search.sapti.me',
        'https://searx.work',
        'https://search.ononoki.org',
        'https://searx.tiekoetter.com',
        'https://search.bus-hit.me',
        'https://priv.au',
    ]
    instances = [i for i in instances if i]

    for instance in instances:
        try:
            response = requests.get(
                f"{instance}/search",
                params={'q': query, 'format': 'json', 'categories': 'general'},
                headers={'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0'},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                results = []
                for r in data.get('results', [])[:num_results]:
                    results.append({
                        'title': r.get('title', ''),
                        'link': r.get('url', ''),
                        'content': r.get('content', '')
                    })
                if results:
                    return results
        except Exception as e:
            print(f"SearXNG {instance} failed: {e}")
            continue
    return []

def search_startpage(query: str, num_results: int = 5):
    """Search using Startpage (scraping)."""
    try:
        response = requests.post(
            'https://www.startpage.com/sp/search',
            data={'query': query, 'cat': 'web'},
            headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                'Accept': 'text/html',
            },
            timeout=10
        )
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')
            results = []
            for item in soup.select('.result')[:num_results]:
                title_el = item.select_one('h2') or item.select_one('a')
                link_el = item.select_one('a[href^="http"]')
                desc_el = item.select_one('p') or item.select_one('.description')
                if link_el:
                    results.append({
                        'title': title_el.get_text(strip=True) if title_el else '',
                        'link': link_el.get('href', ''),
                        'content': desc_el.get_text(strip=True) if desc_el else ''
                    })
            return results
    except Exception as e:
        print(f"Startpage search failed: {e}")
    return []

def search_brave(query: str, num_results: int = 5, api_key: str = None):
    """Search using Brave Search API."""
    if api_key is None:
        api_key = os.environ.get('BRAVE_API_KEY')
    if not api_key:
        print("Brave API key not set")
        return []

    try:
        response = requests.get(
            'https://api.search.brave.com/res/v1/web/search',
            params={'q': query, 'count': num_results},
            headers={'X-Subscription-Token': api_key, 'Accept': 'application/json'},
            timeout=10
        )
        if response.status_code == 200:
            data = response.json()
            results = []
            for r in data.get('web', {}).get('results', [])[:num_results]:
                results.append({
                    'title': r.get('title', ''),
                    'link': r.get('url', ''),
                    'content': r.get('description', '')
                })
            return results
        print(f"Brave search failed ({response.status_code}): {response.text[:200]}")
    except Exception as e:
        print(f"Brave search failed: {e}")
    return []

def search_serply(query: str, num_results: int = 5, api_key: str = None):
    """Search Google results using the Serply API."""
    if api_key is None:
        api_key = os.environ.get('SERPLY_API_KEY')
    if not api_key:
        print("Serply API key not set")
        return []

    try:
        response = requests.get(
            'https://api.serply.io/v1/search/',
            params={'q': query, 'num': num_results},
            headers={'X-Api-Key': api_key, 'Accept': 'application/json', 'User-Agent': 'npcpy'},
            timeout=30
        )
        if response.status_code == 200:
            data = response.json()
            results = []
            for r in data.get('results', [])[:num_results]:
                results.append({
                    'title': r.get('title', ''),
                    'link': r.get('link', ''),
                    'content': r.get('description', '')
                })
            return results
        print(f"Serply search failed ({response.status_code}): {response.text[:200]}")
    except Exception as e:
        print(f"Serply search failed: {e}")
    return []

def search_searchapi(query: str, num_results: int = 5, api_key: str = None):
    """Search Google results using the SearchApi API (https://www.searchapi.io/docs/google)."""
    if api_key is None:
        api_key = os.environ.get('SEARCHAPI_API_KEY')
    if not api_key:
        print("SearchApi API key not set")
        return []

    try:
        # Google ignores a per-request result count, so one page (~10 rows) is
        # requested and trimmed client-side. The key travels only in the header.
        response = requests.get(
            'https://www.searchapi.io/api/v1/search',
            params={'engine': 'google', 'q': query},
            headers={'Authorization': f'Bearer {api_key}', 'Accept': 'application/json', 'User-Agent': 'npcpy'},
            timeout=30
        )
        if response.status_code == 200:
            data = response.json()
            results = []
            for r in data.get('organic_results', [])[:num_results]:
                results.append({
                    'title': r.get('title', ''),
                    'link': r.get('link', ''),
                    'content': r.get('snippet', '')
                })
            return results
        try:
            error = response.json().get('error') or response.text[:200]
        except Exception:
            error = response.text[:200]
        print(f"SearchApi search failed ({response.status_code}): {error}")
    except Exception as e:
        print(f"SearchApi search failed: {e}")
    return []

def search_keenable(query: str, num_results: int = 5, api_key: str = None):
    """Search using the Keenable API. Works without a key; KEENABLE_API_KEY lifts rate limits."""
    if api_key is None:
        api_key = os.environ.get('KEENABLE_API_KEY')

    headers = {'Accept': 'application/json', 'User-Agent': 'npcpy', 'X-Keenable-Title': 'npcpy'}
    if api_key:
        url = 'https://api.keenable.ai/v1/search'
        headers['X-API-Key'] = api_key
    else:
        url = 'https://api.keenable.ai/v1/search/public'

    try:
        response = requests.post(
            url,
            json={'query': query, 'max_results': min(num_results, 50)},
            headers=headers,
            timeout=10
        )
        if response.status_code == 200:
            data = response.json()
            results = []
            for r in data.get('results', [])[:num_results]:
                content = r.get('snippet') or r.get('description') or ''
                results.append({
                    'title': r.get('title', ''),
                    'link': r.get('url', ''),
                    'content': (
                        content[:500] + "..." if len(content) > 500 else content
                    ),
                })
            return results
        print(f"Keenable search failed ({response.status_code}): {response.text[:200]}")
    except Exception as e:
        print(f"Keenable search failed: {e}")
    return []

def search_firecrawl(query: str, num_results: int = 5, api_key: str = None):
    """Search the web using the Firecrawl Search API."""
    if api_key is None:
        api_key = os.environ.get('FIRECRAWL_API_KEY')
    if not api_key:
        print("Firecrawl API key not set")
        return []

    try:
        response = requests.post(
            'https://api.firecrawl.dev/v2/search',
            json={'query': query, 'limit': num_results, 'sources': ['web'], 'integration': '_npcpy'},
            headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json', 'User-Agent': 'npcpy'},
            timeout=30
        )
        if response.status_code == 200:
            data = response.json()
            results = []
            for r in (data.get('data') or {}).get('web', [])[:num_results]:
                results.append({
                    'title': r.get('title', ''),
                    'link': r.get('url', ''),
                    'content': r.get('description', '')
                })
            return results
        print(f"Firecrawl search failed ({response.status_code}): {response.text[:200]}")
    except Exception as e:
        print(f"Firecrawl search failed: {e}")
    return []

def search_sofya(query: str, num_results: int = 5, api_key: str = None):
    """Search the web using the Sofya Search API."""
    if api_key is None:
        api_key = os.environ.get('SOFYA_API_KEY')
    if not api_key:
        print("Sofya API key not set")
        return []

    try:
        response = requests.post(
            'https://sofya.co/v1/search',
            json={'query': query, 'max_results': max(1, min(num_results, 20)), 'search_depth': 'snippets'},
            headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json', 'User-Agent': 'npcpy'},
            timeout=30
        )
        if response.status_code == 200:
            data = response.json()
            results = []
            for r in data.get('results', [])[:num_results]:
                results.append({
                    'title': r.get('title', ''),
                    'link': r.get('url', ''),
                    'content': r.get('content', '')
                })
            return results
        print(f"Sofya search failed ({response.status_code}): {response.text[:200]}")
    except Exception as e:
        print(f"Sofya search failed: {e}")
    return []

def search_tapline(query: str, num_results: int = 5, api_key: str = None):
    """Search the web through Tapline's Brave Search endpoint (https://tapline.sh)."""
    if api_key is None:
        api_key = os.environ.get('TAPLINE_API_KEY')
    if not api_key:
        print("Tapline API key not set")
        return []

    try:
        response = requests.get(
            'https://api.tapline.sh/v1/brave-search/search',
            params={'query': query},
            headers={'X-API-Key': api_key, 'Accept': 'application/json', 'User-Agent': 'npcpy'},
            timeout=30
        )
        if response.status_code == 200:
            data = response.json()
            results = []
            for r in data.get('results', [])[:num_results]:
                results.append({
                    'title': r.get('title', ''),
                    'link': r.get('url', ''),
                    'content': r.get('description', '')
                })
            return results
        print(f"Tapline search failed ({response.status_code}): {response.text[:200]}")
    except Exception as e:
        print(f"Tapline search failed: {e}")
    return []

def search_specstream(query: str, num_results: int = 5, api_key: str = None):
    """Search the web through SpecStream (https://specstream.ai)."""
    if api_key is None:
        api_key = os.environ.get('SPECSTREAM_API_KEY')
    if not api_key:
        print("SpecStream API key not set")
        return []

    try:
        response = requests.get(
            'https://api.specstream.ai/v1/web-search',
            params={'q': query, 'num': min(num_results, 100), 'speed': 'fast', 'passages': 'true'},
            headers={'Authorization': f'Bearer {api_key}', 'Accept': 'application/json', 'User-Agent': 'npcpy'},
            timeout=30
        )
        if response.status_code == 200:
            data = response.json().get('data') or {}
            results = []
            for r in (data.get('sources') or [])[:num_results]:
                highlights = [h for h in (r.get('highlights') or []) if h]
                results.append({
                    'title': r.get('title') or '',
                    'link': r.get('url') or '',
                    'content': '\n'.join(highlights) or r.get('snippet') or ''
                })
            return results
        print(f"SpecStream search failed ({response.status_code}): {response.text[:200]}")
    except Exception as e:
        print(f"SpecStream search failed: {e}")
    return []

def search_tinyfish(query: str, num_results: int = 5, api_key: str = None):
    """Search the web through TinyFish (https://docs.tinyfish.ai).

    Sends no location or language, so TinyFish uses its US/English default.
    """
    if api_key is None:
        api_key = os.environ.get('TINYFISH_API_KEY')
    if isinstance(api_key, str):
        api_key = api_key.strip()
    if not api_key:
        print("TinyFish API key not set")
        return []
    # requests echoes a malformed header value, key included, in its error.
    if not isinstance(api_key, str) or not all('!' <= c <= '~' for c in api_key):
        print("TinyFish API key is malformed (expected printable ASCII, no spaces)")
        return []

    try:
        response = requests.get(
            'https://api.search.tinyfish.ai',
            params={'query': query[:2000]},
            headers={'X-API-Key': api_key, 'Accept': 'application/json', 'User-Agent': 'npcpy', 'X-TF-Client-Name': 'npcpy'},
            timeout=30,
            # A redirect would resend the key header to another host.
            allow_redirects=False,
        )
        if response.status_code == 200:
            results = []
            for r in response.json().get('results') or []:
                url = r.get('url') if isinstance(r, dict) else None
                if not isinstance(url, str) or not url.startswith(('http://', 'https://')):
                    continue
                title, snippet = r.get('title'), r.get('snippet')
                results.append({
                    'title': title if isinstance(title, str) and title else url,
                    'link': url,
                    'content': snippet if isinstance(snippet, str) else ''
                })
            return results[:max(num_results, 0)]
        print(f"TinyFish search failed ({response.status_code}): {response.text[:200]}")
    except Exception as e:
        print(f"TinyFish search failed: {type(e).__name__}")
    return []

def search_webrouter(query: str, num_results: int = 5, api_key: str = None, backend: str = 'auto'):
    """Search the web through WebRouter (https://github.com/Nimbleway/webrouter).

    With no key it uses WebRouter's keyless search backends and falls back
    between them. Keys in the environment are not read: to use a keyed
    backend, pass its name as `backend` (for example 'brave') with `api_key`.
    """
    try:
        from web_router import WebRouter
    except ImportError:
        print('webrouter not installed. Install it with: pip install "webrouter>=0.17.0"')
        return []

    backend = backend or 'auto'
    provider_config = {}
    if api_key:
        if backend == 'auto':
            print("WebRouter: pass a backend name (for example provider='webrouter:brave') with api_key")
            return []
        provider_config[backend] = {'api_key': api_key}

    try:
        with WebRouter(backend, use_environment=False, provider_config=provider_config) as router:
            response = router.search(query, max_results=num_results, data_apis=False)
        return [
            {
                'title': r.title or '',
                'link': r.url or '',
                'content': r.description or r.content or ''
            }
            for r in (response.results or [])[:num_results]
        ]
    except Exception as e:
        message = str(e)[:200]
        if api_key:
            message = message.replace(api_key, '***')
        print(f"WebRouter search failed ({type(e).__name__}): {message}")
    return []

def extract_webrouter(urls, api_key: str = None, backend: str = 'auto', max_chars: int = None):
    """Read the full text of one or more pages through WebRouter, for example
    the links that search_web returned.

    With no key it uses WebRouter's keyless extract backends and falls back
    between them. Keys in the environment are not read: to use a keyed
    backend, pass its name as `backend` (for example 'firecrawl') with `api_key`.
    Returns a list of {'title', 'link', 'content'} dicts, one per page that came
    back, with `content` in markdown and cut to `max_chars` when given.
    """
    try:
        from web_router import WebRouter
    except ImportError:
        print('webrouter not installed. Install it with: pip install "webrouter>=0.17.0"')
        return []

    if isinstance(urls, str):
        urls = [urls]
    urls = [u for u in (urls or []) if u]
    if not urls:
        return []

    backend = backend or 'auto'
    provider_config = {}
    if api_key:
        if backend == 'auto':
            print("WebRouter: pass a backend name (for example backend='firecrawl') with api_key")
            return []
        provider_config[backend] = {'api_key': api_key}

    try:
        with WebRouter(backend, use_environment=False, provider_config=provider_config) as router:
            response = router.extract(urls, format='markdown', data_apis=False)
        for failure in response.failures or []:
            error = failure.error[:200].replace(api_key, '***') if api_key else failure.error[:200]
            print(f"WebRouter could not read {failure.url}: {error}")
        return [
            {
                'title': d.title or '',
                'link': d.url or '',
                'content': (d.content or '')[:max_chars] if max_chars else (d.content or '')
            }
            for d in (response.documents or [])
        ]
    except Exception as e:
        message = str(e)[:200]
        if api_key:
            message = message.replace(api_key, '***')
        print(f"WebRouter extract failed ({type(e).__name__}): {message}")
    return []

def search_perplexity(
    query: str,
    api_key: str = None,
    model: str = "sonar",
    max_tokens: int = 400,
    temperature: float = 0.2,
    top_p: float = 0.9,
):
    if api_key is None:
        api_key = os.environ.get("PERPLEXITY_API_KEY")
        if api_key is None:
            raise ValueError("PERPLEXITY_API_KEY not set. Set it in your environment.")
        
    
    url = "https://api.perplexity.ai/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Be precise and concise."},
            {"role": "user", "content": query},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "return_images": False,
        "return_related_questions": False,
        "top_k": 0,
        "stream": False,
        "presence_penalty": 0,
        "frequency_penalty": 1,
        "response_format": None,
    }

    
    headers = {"Authorization": f"Bearer {api_key}", 
               "Content-Type": "application/json",
               "X-Pplx-Integration": "npcpy"}

    response = requests.post(url,
                             json=payload,
                             headers=headers)

    if response.status_code != 200:
        raise Exception(f"Perplexity API error {response.status_code}: {response.text[:200]}")

    data = response.json()
    return [data["choices"][0]["message"]["content"], data.get("citations", [])]

def search_web(
    query: str,
    num_results: int = 5,
    provider: str=None,
    api_key=None,
    perplexity_kwargs: Optional[Dict[str, Any]] = None,
) -> List:
    """
    Function Description:
        This function searches the web for information based on a query.
    Args:
        query: The search query.
    Keyword Args:
        num_results: The number of search results to retrieve.
        provider: The search engine provider to use ('perplexity' or 'duckduckgo').
    Returns:
        A list of dictionaries with 'title', 'link', and 'content' keys.
    """
    if perplexity_kwargs is None:
        perplexity_kwargs = {}
    results = []
    if provider is None:
        provider = 'startpage'

    if provider == "perplexity":
        search_result = search_perplexity(query, api_key=api_key, **perplexity_kwargs)

        return search_result

    if provider == "startpage":
        results = search_startpage(query, num_results=num_results)
        if not results:
            print("Startpage failed, falling back to searxng")
            provider = 'searxng'

    if provider == "searxng":
        results = search_searxng(query, num_results=num_results)
        if not results:
            print("SearXNG failed, falling back to duckduckgo")
            provider = 'duckduckgo'

    if provider == "duckduckgo":
        try:
            with DDGS() as ddgs:
                search_results = ddgs.text(query, max_results=num_results)
                results = [
                    {"title": r["title"], "link": r["href"], "content": r["body"]}
                    for r in search_results
                ]
        except Exception as e:
            print("DuckDuckGo search failed: ", e)
            results = []
    elif provider == 'exa':
        results = [
            {"title": r.title, "link": r.url, "content": r.text or ""}
            for r in search_exa(query, api_key=api_key, top_k=num_results)
        ]

    elif provider == 'brave':
        results = search_brave(query, num_results=num_results, api_key=api_key)

    elif provider == 'serply':
        results = search_serply(query, num_results=num_results, api_key=api_key)

    elif provider == 'searchapi':
        results = search_searchapi(query, num_results=num_results, api_key=api_key)

    elif provider == 'keenable':
        results = search_keenable(query, num_results=num_results, api_key=api_key)

    elif provider == 'firecrawl':
        results = search_firecrawl(query, num_results=num_results, api_key=api_key)

    elif provider == 'sofya':
        results = search_sofya(query, num_results=num_results, api_key=api_key)

    elif provider == 'tapline':
        results = search_tapline(query, num_results=num_results, api_key=api_key)

    elif provider == 'specstream':
        results = search_specstream(query, num_results=num_results, api_key=api_key)

    elif provider == 'tinyfish':
        results = search_tinyfish(query, num_results=num_results, api_key=api_key)

    elif provider == 'webrouter' or provider.startswith('webrouter:'):
        backend = provider.partition(':')[2] or 'auto'
        results = search_webrouter(query, num_results=num_results, api_key=api_key, backend=backend)

    elif provider == 'google':
        if _google_search is None:
            print("googlesearch-python not installed, falling back to duckduckgo")
            return search_web(query, num_results=num_results, provider='duckduckgo')
        urls = list(_google_search(query, num_results=num_results))
        
        
        
        for url in urls:
            try:
                
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
                }
                response = requests.get(url, headers=headers, timeout=5)
                response.raise_for_status()

                
                soup = BeautifulSoup(response.text, "html.parser")

                
                title = soup.title.string if soup.title else url

                
                content = " ".join([p.get_text() for p in soup.find_all("p")])
                content = " ".join(content.split())  

                results.append(
                    {
                        "title": title,
                        "link": url,
                        "content": (
                            content[:500] + "..." if len(content) > 500 else content
                        ),
                    }
                )

            except Exception as e:
                print(f"Error fetching {url}: {str(e)}")
                continue

    
    
    content_str = "\n".join(
        [r["content"] + "\n Citation: " + r["link"] + "\n\n\n" for r in results]
    )
    link_str = "\n".join([r["link"] + "\n" for r in results])
    return [content_str, link_str]

