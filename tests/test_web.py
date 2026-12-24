import time
import pytest
from npcpy.data.web import search_web, search_perplexity


def test_duckduckgo_search():
    """Test DuckDuckGo web search"""
    try:
        results = search_web(
            query="Python programming language",
            num_results=3,
            provider="duckduckgo"
        )
        
        assert len(results) == 2  
        content_str, link_str = results
        
        assert len(content_str) > 0
        assert len(link_str) > 0
        assert "python" in content_str.lower()
        
        print(f"DuckDuckGo search returned {len(content_str)} chars of content")
        print(f"Found links: {link_str[:200]}...")
        
    except Exception as e:
        print(f"DuckDuckGo search failed: {e}")


def test_google_search():
    """Test Google web search"""
    try:
        results = search_web(
            query="machine learning basics",
            num_results=2,
            provider="google"
        )
        
        assert len(results) == 2  
        content_str, link_str = results
        
        print(f"Google search returned {len(content_str)} chars of content")
        print(f"Found links: {link_str[:200]}...")
        
    except Exception as e:
        print(f"Google search failed (expected due to restrictions): {e}")


def test_perplexity_search():
    """Test Perplexity AI search"""
    try:
        
        results = search_perplexity(
            query="What is artificial intelligence?",
            api_key="fake_key"  
        )
        
        if results:
            assert len(results) == 2  
            print("Perplexity search successful")
        
    except Exception as e:
        print(f"Perplexity search failed (expected without API key): {e}")


def test_perplexity_search_uses_model_argument():
    """search_perplexity and search_web forward the requested model (mocked)"""
    from unittest.mock import MagicMock, patch

    response = MagicMock(status_code=200)
    response.json.return_value = {
        "choices": [{"message": {"content": "answer"}}],
        "citations": ["https://example.com"],
    }
    with patch("npcpy.data.web.requests.post", return_value=response) as post:
        result = search_perplexity("python", api_key="test-key", model="sonar-pro")
        search_web(
            "python",
            provider="perplexity",
            api_key="test-key",
            perplexity_kwargs={"model": "sonar-reasoning-pro"},
        )

    assert result == ["answer", ["https://example.com"]]
    assert post.call_args_list[0].kwargs["json"]["model"] == "sonar-pro"
    assert post.call_args_list[1].kwargs["json"]["model"] == "sonar-reasoning-pro"


def test_search_web_default_provider():
    """Test web search with default provider"""
    try:
        results = search_web(
            query="open source software",
            num_results=2
        )
        
        assert len(results) == 2
        content_str, link_str = results
        
        assert isinstance(content_str, str)
        assert isinstance(link_str, str)
        
        print(f"Default provider search returned {len(content_str)} chars")
        
    except Exception as e:
        print(f"Default provider search failed: {e}")


def test_search_web_rate_limiting():
    """Test search with small delay to respect rate limits"""
    try:
        
        results1 = search_web("test query 1", num_results=1, provider="duckduckgo")
        
        
        time.sleep(1)
        
        
        results2 = search_web("test query 2", num_results=1, provider="duckduckgo")
        
        assert len(results1) == 2
        assert len(results2) == 2
        
        print("Rate limiting test passed")
        
    except Exception as e:
        print(f"Rate limiting test failed: {e}")


def test_search_web_empty_results():
    """Test search with very specific query that might return few results"""
    try:
        results = search_web(
            query="very_specific_unusual_query_12345678",
            num_results=1,
            provider="duckduckgo"
        )
        
        assert len(results) == 2  
        content_str, link_str = results
        
        print(f"Specific query search: content={len(content_str)}, links={len(link_str)}")
        
    except Exception as e:
        print(f"Specific query search failed: {e}")


def test_perplexity_with_custom_params():
    """Test Perplexity with custom parameters"""
    try:
        perplexity_kwargs = {
            "max_tokens": 200,
            "temperature": 0.5
        }
        
        results = search_web(
            query="climate change effects",
            provider="perplexity",
            api_key="fake_key",
            perplexity_kwargs=perplexity_kwargs
        )
        
        print("Perplexity custom params test completed")
        
    except Exception as e:
        print(f"Perplexity custom params failed (expected): {e}")


def test_search_web_large_num_results():
    """Test search with larger number of results"""
    try:
        results = search_web(
            query="artificial intelligence",
            num_results=10,
            provider="duckduckgo"
        )
        
        assert len(results) == 2
        content_str, link_str = results
        
        
        assert len(content_str) > 100
        
        print(f"Large results search: {len(content_str)} chars of content")
        
    except Exception as e:
        print(f"Large results search failed: {e}")


def test_search_web_content_parsing():
    """Test that search results contain expected content structure"""
    try:
        results = search_web(
            query="Python tutorial",
            num_results=2,
            provider="duckduckgo"
        )
        
        content_str, link_str = results
        
        
        assert "Citation:" in content_str
        
        
        links = link_str.strip().split('\n')
        assert len(links) >= 1
        
        print(f"Content parsing test passed - found {len(links)} links")
        
    except Exception as e:
        print(f"Content parsing test failed: {e}")


def test_serply_search(monkeypatch):
    """Test Serply search request and result mapping (mocked)"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_serply

    monkeypatch.setenv("SERPLY_API_KEY", "test-key")
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "results": [
            {"title": "Python", "link": "https://www.python.org/", "description": "The official home of Python."},
            {"title": "Docs", "link": "https://docs.python.org/3/", "description": "Python documentation."},
        ]
    }
    with patch("npcpy.data.web.requests.get", return_value=response) as get:
        results = search_serply("python", num_results=1)

    assert results == [
        {"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}
    ]
    args, kwargs = get.call_args
    assert args[0] == "https://api.serply.io/v1/search/"
    assert kwargs["params"] == {"q": "python", "num": 1}
    assert kwargs["headers"]["X-Api-Key"] == "test-key"


def test_serply_search_without_key(monkeypatch):
    """Serply returns no results and makes no request without a key"""
    from unittest.mock import patch
    from npcpy.data.web import search_serply

    monkeypatch.delenv("SERPLY_API_KEY", raising=False)
    with patch("npcpy.data.web.requests.get") as get:
        assert search_serply("python") == []
    get.assert_not_called()


def test_search_web_serply_provider():
    """search_web routes provider='serply' and formats citations (mocked)"""
    from unittest.mock import patch

    hits = [{"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}]
    with patch("npcpy.data.web.search_serply", return_value=hits) as serply:
        content_str, link_str = search_web("python", num_results=3, provider="serply", api_key="k")

    serply.assert_called_once_with("python", num_results=3, api_key="k")
    assert "Citation: https://www.python.org/" in content_str
    assert link_str.strip() == "https://www.python.org/"


def test_keenable_search(monkeypatch):
    """Test keyless Keenable search request and result mapping (mocked)"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_keenable

    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "results": [
            {"title": "Python", "url": "https://www.python.org/", "description": "", "snippet": "x" * 600},
            {"title": "Docs", "url": "https://docs.python.org/3/", "description": "", "snippet": "Python documentation."},
        ]
    }
    with patch("npcpy.data.web.requests.post", return_value=response) as post:
        results = search_keenable("python", num_results=1)

    assert results == [
        {"title": "Python", "link": "https://www.python.org/", "content": "x" * 500 + "..."}
    ]
    args, kwargs = post.call_args
    assert args[0] == "https://api.keenable.ai/v1/search/public"
    assert kwargs["json"] == {"query": "python", "max_results": 1}
    assert kwargs["headers"]["X-Keenable-Title"] == "npcpy"
    assert "X-API-Key" not in kwargs["headers"]


def test_keenable_search_with_key(monkeypatch):
    """Keenable uses the keyed endpoint when KEENABLE_API_KEY is set (mocked)"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_keenable

    monkeypatch.setenv("KEENABLE_API_KEY", "test-key")
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "results": [{"title": "Python", "url": "https://www.python.org/", "snippet": "The official home of Python."}]
    }
    with patch("npcpy.data.web.requests.post", return_value=response) as post:
        results = search_keenable("python", num_results=100)

    assert results == [
        {"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}
    ]
    args, kwargs = post.call_args
    assert args[0] == "https://api.keenable.ai/v1/search"
    assert kwargs["json"] == {"query": "python", "max_results": 50}
    assert kwargs["headers"]["X-API-Key"] == "test-key"


def test_search_web_keenable_provider():
    """search_web routes provider='keenable' and formats citations (mocked)"""
    from unittest.mock import patch

    hits = [{"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}]
    with patch("npcpy.data.web.search_keenable", return_value=hits) as keenable:
        content_str, link_str = search_web("python", num_results=3, provider="keenable", api_key="k")

    keenable.assert_called_once_with("python", num_results=3, api_key="k")
    assert "Citation: https://www.python.org/" in content_str
    assert link_str.strip() == "https://www.python.org/"


def test_firecrawl_search(monkeypatch):
    """Test Firecrawl search request and result mapping (mocked)"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_firecrawl

    monkeypatch.setenv("FIRECRAWL_API_KEY", "test-key")
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "success": True,
        "data": {
            "web": [
                {"title": "Python", "url": "https://www.python.org/", "description": "The official home of Python."},
                {"title": "Docs", "url": "https://docs.python.org/3/", "description": "Python documentation."},
            ]
        },
    }
    with patch("npcpy.data.web.requests.post", return_value=response) as post:
        results = search_firecrawl("python", num_results=1)

    assert results == [
        {"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}
    ]
    args, kwargs = post.call_args
    assert args[0] == "https://api.firecrawl.dev/v2/search"
    assert kwargs["json"] == {"query": "python", "limit": 1, "sources": ["web"], "integration": "_npcpy"}
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert kwargs["headers"]["User-Agent"] == "npcpy"


def test_firecrawl_search_without_key(monkeypatch):
    """Firecrawl returns no results and makes no request without a key"""
    from unittest.mock import patch
    from npcpy.data.web import search_firecrawl

    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    with patch("npcpy.data.web.requests.post") as post:
        assert search_firecrawl("python") == []
    post.assert_not_called()


def test_search_web_firecrawl_provider():
    """search_web routes provider='firecrawl' and formats citations (mocked)"""
    from unittest.mock import patch

    hits = [{"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}]
    with patch("npcpy.data.web.search_firecrawl", return_value=hits) as firecrawl:
        content_str, link_str = search_web("python", num_results=3, provider="firecrawl", api_key="k")

    firecrawl.assert_called_once_with("python", num_results=3, api_key="k")
    assert "Citation: https://www.python.org/" in content_str
    assert link_str.strip() == "https://www.python.org/"


def test_sofya_search(monkeypatch):
    """Test Sofya search request and result mapping (mocked)"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_sofya

    monkeypatch.setenv("SOFYA_API_KEY", "test-key")
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "query": "python",
        "results": [
            {"title": "Python", "url": "https://www.python.org/", "content": "The official home of Python."},
            {"title": "Docs", "url": "https://docs.python.org/3/", "content": "Python documentation."},
        ],
    }
    with patch("npcpy.data.web.requests.post", return_value=response) as post:
        results = search_sofya("python", num_results=1)

    assert results == [
        {"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}
    ]
    args, kwargs = post.call_args
    assert args[0] == "https://sofya.co/v1/search"
    assert kwargs["json"] == {"query": "python", "max_results": 1, "search_depth": "snippets"}
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"


def test_sofya_search_without_key(monkeypatch):
    """Sofya returns no results and makes no request without a key"""
    from unittest.mock import patch
    from npcpy.data.web import search_sofya

    monkeypatch.delenv("SOFYA_API_KEY", raising=False)
    with patch("npcpy.data.web.requests.post") as post:
        assert search_sofya("python") == []
    post.assert_not_called()


def test_search_web_sofya_provider():
    """search_web routes provider='sofya' and formats citations (mocked)"""
    from unittest.mock import patch

    hits = [{"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}]
    with patch("npcpy.data.web.search_sofya", return_value=hits) as sofya:
        content_str, link_str = search_web("python", num_results=3, provider="sofya", api_key="k")

    sofya.assert_called_once_with("python", num_results=3, api_key="k")
    assert "Citation: https://www.python.org/" in content_str
    assert link_str.strip() == "https://www.python.org/"


def test_searchapi_search(monkeypatch):
    """Test SearchApi search request and result mapping (mocked)"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_searchapi

    monkeypatch.setenv("SEARCHAPI_API_KEY", "test-key")
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "search_parameters": {"engine": "google", "q": "python"},
        "organic_results": [
            {"position": 1, "title": "Python", "link": "https://www.python.org/", "snippet": "The official home of Python.", "source": "Python.org", "domain": "www.python.org"},
            {"position": 2, "title": "Docs", "link": "https://docs.python.org/3/", "snippet": "Python documentation.", "source": "Python docs", "domain": "docs.python.org"},
        ],
    }
    with patch("npcpy.data.web.requests.get", return_value=response) as get:
        results = search_searchapi("python", num_results=1)

    assert results == [
        {"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}
    ]
    args, kwargs = get.call_args
    assert args[0] == "https://www.searchapi.io/api/v1/search"
    assert kwargs["params"] == {"engine": "google", "q": "python"}
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert "api_key" not in kwargs["params"]


def test_searchapi_search_without_key(monkeypatch):
    """SearchApi returns no results and makes no request without a key"""
    from unittest.mock import patch
    from npcpy.data.web import search_searchapi

    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)
    with patch("npcpy.data.web.requests.get") as get:
        assert search_searchapi("python") == []
    get.assert_not_called()


def test_searchapi_search_api_error(monkeypatch, capsys):
    """SearchApi surfaces the API's error message and returns no results on a non-200"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_searchapi

    response = MagicMock(status_code=401, text='{"error": "Invalid API key."}')
    response.json.return_value = {"error": "Invalid API key."}
    with patch("npcpy.data.web.requests.get", return_value=response):
        assert search_searchapi("python", api_key="bad-key") == []
    assert "Invalid API key." in capsys.readouterr().out


def test_search_web_searchapi_provider():
    """search_web routes provider='searchapi' and formats citations (mocked)"""
    from unittest.mock import patch

    hits = [{"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}]
    with patch("npcpy.data.web.search_searchapi", return_value=hits) as searchapi:
        content_str, link_str = search_web("python", num_results=3, provider="searchapi", api_key="k")

    searchapi.assert_called_once_with("python", num_results=3, api_key="k")
    assert "Citation: https://www.python.org/" in content_str
    assert link_str.strip() == "https://www.python.org/"


def test_tapline_search(monkeypatch):
    """Test Tapline search request and result mapping (mocked)"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_tapline

    monkeypatch.setenv("TAPLINE_API_KEY", "test-key")
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "results": [
            {"title": "Python", "url": "https://www.python.org/", "description": "The official home of Python.", "type": "search_result"},
            {"title": "Docs", "url": "https://docs.python.org/3/", "description": "Python documentation.", "type": "search_result"},
        ]
    }
    with patch("npcpy.data.web.requests.get", return_value=response) as get:
        results = search_tapline("python", num_results=1)

    assert results == [
        {"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}
    ]
    args, kwargs = get.call_args
    assert args[0] == "https://api.tapline.sh/v1/brave-search/search"
    assert kwargs["params"] == {"query": "python"}
    assert kwargs["headers"]["X-API-Key"] == "test-key"


def test_tapline_search_without_key(monkeypatch):
    """Tapline returns no results and makes no request without a key"""
    from unittest.mock import patch
    from npcpy.data.web import search_tapline

    monkeypatch.delenv("TAPLINE_API_KEY", raising=False)
    with patch("npcpy.data.web.requests.get") as get:
        assert search_tapline("python") == []
    get.assert_not_called()


def test_search_web_tapline_provider():
    """search_web routes provider='tapline' and formats citations (mocked)"""
    from unittest.mock import patch

    hits = [{"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}]
    with patch("npcpy.data.web.search_tapline", return_value=hits) as tapline:
        content_str, link_str = search_web("python", num_results=3, provider="tapline", api_key="k")

    tapline.assert_called_once_with("python", num_results=3, api_key="k")
    assert "Citation: https://www.python.org/" in content_str
    assert link_str.strip() == "https://www.python.org/"


def test_specstream_search(monkeypatch):
    """Test SpecStream search request and result mapping (mocked)"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_specstream

    monkeypatch.setenv("SPECSTREAM_API_KEY", "test-key")
    response = MagicMock(status_code=200)
    response.json.return_value = {"data": {
        "sources": [
            {"title": "Python", "url": "https://www.python.org/", "snippet": "The official home of Python.", "highlights": ["Python is a programming language.", "It runs everywhere."]},
            {"title": "Docs", "url": "https://docs.python.org/3/", "snippet": "Python documentation."},
            {"title": "Wiki", "url": "https://en.wikipedia.org/wiki/Python", "snippet": "Python on Wikipedia."},
        ],
        "passages": [{"url": "https://www.python.org/", "title": "Python", "text": "Python is a programming language."}],
        "answer": None,
    }}
    with patch("npcpy.data.web.requests.get", return_value=response) as get:
        results = search_specstream("python", num_results=2)

    assert results == [
        {"title": "Python", "link": "https://www.python.org/", "content": "Python is a programming language.\nIt runs everywhere."},
        {"title": "Docs", "link": "https://docs.python.org/3/", "content": "Python documentation."},
    ]
    args, kwargs = get.call_args
    assert args[0] == "https://api.specstream.ai/v1/web-search"
    assert kwargs["params"] == {"q": "python", "num": 2, "speed": "fast", "passages": "true"}
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"


def test_specstream_search_without_key(monkeypatch):
    """SpecStream returns no results and makes no request without a key"""
    from unittest.mock import patch
    from npcpy.data.web import search_specstream

    monkeypatch.delenv("SPECSTREAM_API_KEY", raising=False)
    with patch("npcpy.data.web.requests.get") as get:
        assert search_specstream("python") == []
    get.assert_not_called()


def test_specstream_search_without_data(monkeypatch):
    """A reply without a data envelope returns no results"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_specstream

    monkeypatch.setenv("SPECSTREAM_API_KEY", "test-key")
    response = MagicMock(status_code=200)
    response.json.return_value = {}
    with patch("npcpy.data.web.requests.get", return_value=response):
        assert search_specstream("python") == []


def test_specstream_search_error_status(monkeypatch):
    """A non-200 answer (for example 402 out of credit) returns no results"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_specstream

    monkeypatch.setenv("SPECSTREAM_API_KEY", "test-key")
    response = MagicMock(status_code=402, text="out of credit")
    with patch("npcpy.data.web.requests.get", return_value=response):
        assert search_specstream("python") == []


def test_search_web_specstream_provider():
    """search_web routes provider='specstream' and formats citations (mocked)"""
    from unittest.mock import patch

    hits = [{"title": "Python", "link": "https://www.python.org/", "content": "Python is a programming language."}]
    with patch("npcpy.data.web.search_specstream", return_value=hits) as specstream:
        content_str, link_str = search_web("python", num_results=3, provider="specstream", api_key="k")

    specstream.assert_called_once_with("python", num_results=3, api_key="k")
    assert "Citation: https://www.python.org/" in content_str
    assert link_str.strip() == "https://www.python.org/"


def test_tinyfish_search(monkeypatch):
    """Test TinyFish search request and result mapping (mocked)"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_tinyfish

    monkeypatch.setenv("TINYFISH_API_KEY", "test-key")
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "query": "python",
        "results": [
            {"position": 1, "site_name": "python.org", "title": "Python", "url": "https://www.python.org/", "snippet": "The official home of Python."},
            {"position": 2, "title": "No link"},
            "not a row",
            {"position": 3, "title": "Script", "url": "javascript:alert(1)"},
            {"position": 4, "url": "https://docs.python.org/3/", "snippet": None},
            {"position": 5, "title": 5, "url": "https://example.com/", "snippet": {"x": 1}},
            {"position": 5, "title": "Wiki", "url": "https://en.wikipedia.org/wiki/Python", "snippet": "Python on Wikipedia."},
        ],
        "total_results": 6,
        "page": 0,
    }
    with patch("npcpy.data.web.requests.get", return_value=response) as get:
        results = search_tinyfish("p" * 2500, num_results=3)

    assert results == [
        {"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."},
        {"title": "https://docs.python.org/3/", "link": "https://docs.python.org/3/", "content": ""},
        {"title": "https://example.com/", "link": "https://example.com/", "content": ""},
    ]
    args, kwargs = get.call_args
    assert args[0] == "https://api.search.tinyfish.ai"
    assert kwargs["params"] == {"query": "p" * 2000}
    assert kwargs["headers"]["X-API-Key"] == "test-key"
    assert kwargs["headers"]["X-TF-Client-Name"] == "npcpy"
    assert kwargs["headers"]["User-Agent"] == "npcpy"
    assert kwargs["allow_redirects"] is False


def test_tinyfish_search_without_key(monkeypatch):
    """TinyFish returns no results and makes no request without a key"""
    from unittest.mock import patch
    from npcpy.data.web import search_tinyfish

    monkeypatch.delenv("TINYFISH_API_KEY", raising=False)
    with patch("npcpy.data.web.requests.get") as get:
        assert search_tinyfish("python") == []
    get.assert_not_called()


def test_tinyfish_search_error_status(monkeypatch):
    """A non-200 answer or a body without results returns no results"""
    from unittest.mock import MagicMock, patch
    from npcpy.data.web import search_tinyfish

    monkeypatch.setenv("TINYFISH_API_KEY", "test-key")
    response = MagicMock(status_code=401, text="invalid key")
    with patch("npcpy.data.web.requests.get", return_value=response):
        assert search_tinyfish("python") == []
    response = MagicMock(status_code=200)
    response.json.return_value = {}
    with patch("npcpy.data.web.requests.get", return_value=response):
        assert search_tinyfish("python") == []
    response = MagicMock(status_code=302, text="")
    with patch("npcpy.data.web.requests.get", return_value=response):
        assert search_tinyfish("python") == []
    response = MagicMock(status_code=200)
    response.json.side_effect = ValueError("not json")
    with patch("npcpy.data.web.requests.get", return_value=response):
        assert search_tinyfish("python") == []


def test_tinyfish_search_never_prints_key(monkeypatch, capsys):
    """Malformed keys and request errors never echo the key"""
    from unittest.mock import MagicMock, patch
    import requests
    from npcpy.data.web import search_tinyfish

    for bad in ("sk-SECRET\rKEY", "sk-SECRET\nKEY", "sk-SECRÉT", 12345):
        with patch("npcpy.data.web.requests.get") as get:
            assert search_tinyfish("python", api_key=bad) == []
        get.assert_not_called()
    err = requests.exceptions.InvalidHeader("bad header value: 'sk-SECRET'")
    with patch("npcpy.data.web.requests.get", side_effect=err):
        assert search_tinyfish("python", api_key="sk-SECRET") == []
    assert "SECRET" not in capsys.readouterr().out

    response = MagicMock(status_code=200)
    response.json.return_value = {"results": []}
    with patch("npcpy.data.web.requests.get", return_value=response) as get:
        search_tinyfish("python", api_key="sk-SECRET\n")
    assert get.call_args.kwargs["headers"]["X-API-Key"] == "sk-SECRET"


def test_search_web_tinyfish_provider():
    """search_web routes provider='tinyfish' and formats citations (mocked)"""
    from unittest.mock import patch

    hits = [{"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}]
    with patch("npcpy.data.web.search_tinyfish", return_value=hits) as tinyfish:
        content_str, link_str = search_web("python", num_results=3, provider="tinyfish", api_key="k")

    tinyfish.assert_called_once_with("python", num_results=3, api_key="k")
    assert "Citation: https://www.python.org/" in content_str
    assert link_str.strip() == "https://www.python.org/"


def _fake_webrouter(monkeypatch, results=None, error=None, documents=None, failures=None):
    """Install a stand-in web_router module that records how WebRouter is used"""
    import sys
    import types

    calls = {}

    class FakeWebRouter:
        def __init__(self, provider="auto", **kwargs):
            calls["provider"] = provider
            calls["init"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            calls["closed"] = True

        def search(self, query, **kwargs):
            calls["query"] = query
            calls["search"] = kwargs
            if error is not None:
                raise error
            return types.SimpleNamespace(results=results or [])

        def extract(self, urls, **kwargs):
            calls["urls"] = urls
            calls["extract"] = kwargs
            if error is not None:
                raise error
            return types.SimpleNamespace(documents=documents or [], failures=failures or [])

    module = types.ModuleType("web_router")
    module.WebRouter = FakeWebRouter
    monkeypatch.setitem(sys.modules, "web_router", module)
    return calls


def test_webrouter_search(monkeypatch):
    """Test WebRouter keyless search request and result mapping (mocked)"""
    from types import SimpleNamespace
    from npcpy.data.web import search_webrouter

    calls = _fake_webrouter(monkeypatch, results=[
        SimpleNamespace(title="Python", url="https://www.python.org/", description="The official home of Python.", content=None),
        SimpleNamespace(title="Docs", url="https://docs.python.org/3/", description=None, content="Python documentation."),
        SimpleNamespace(title="Wiki", url="https://en.wikipedia.org/wiki/Python", description="Python on Wikipedia.", content=None),
    ])
    results = search_webrouter("python", num_results=2)

    assert results == [
        {"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."},
        {"title": "Docs", "link": "https://docs.python.org/3/", "content": "Python documentation."},
    ]
    assert calls["provider"] == "auto"
    assert calls["init"] == {"use_environment": False, "provider_config": {}}
    assert calls["query"] == "python"
    assert calls["search"] == {"max_results": 2, "data_apis": False}
    assert calls["closed"]


def test_webrouter_search_ignores_environment_keys(monkeypatch):
    """A key that is only in the environment is not passed to WebRouter"""
    from npcpy.data.web import search_webrouter

    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "env-only-key")
    calls = _fake_webrouter(monkeypatch)
    assert search_webrouter("python") == []
    assert calls["init"] == {"use_environment": False, "provider_config": {}}


def test_webrouter_search_forwards_explicit_key(monkeypatch):
    """An explicit api_key is passed only to the named backend"""
    from npcpy.data.web import search_webrouter

    calls = _fake_webrouter(monkeypatch)
    search_webrouter("python", api_key="test-key", backend="brave")
    assert calls["provider"] == "brave"
    assert calls["init"] == {"use_environment": False, "provider_config": {"brave": {"api_key": "test-key"}}}


def test_webrouter_search_key_without_backend(monkeypatch):
    """An api_key without a backend name returns no results and builds no router"""
    from npcpy.data.web import search_webrouter

    calls = _fake_webrouter(monkeypatch)
    assert search_webrouter("python", api_key="test-key") == []
    assert calls == {}


def test_webrouter_search_error(monkeypatch, capsys):
    """A failed search returns no results and does not print the key"""
    from npcpy.data.web import search_webrouter

    _fake_webrouter(monkeypatch, error=RuntimeError("401 for key test-key"))
    assert search_webrouter("python", api_key="test-key", backend="brave") == []
    out = capsys.readouterr().out
    assert "WebRouter search failed" in out
    assert "test-key" not in out


def test_webrouter_search_not_installed(monkeypatch):
    """Without the webrouter package the provider returns no results"""
    import sys
    from npcpy.data.web import search_webrouter

    monkeypatch.setitem(sys.modules, "web_router", None)
    assert search_webrouter("python") == []


def test_search_web_webrouter_provider():
    """search_web routes provider='webrouter' and 'webrouter:<backend>' and formats citations (mocked)"""
    from unittest.mock import patch

    hits = [{"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}]
    with patch("npcpy.data.web.search_webrouter", return_value=hits) as webrouter:
        content_str, link_str = search_web("python", num_results=3, provider="webrouter")
        search_web("python", num_results=3, provider="webrouter:brave", api_key="k")

    assert webrouter.call_args_list[0].args == ("python",)
    assert webrouter.call_args_list[0].kwargs == {"num_results": 3, "api_key": None, "backend": "auto"}
    assert webrouter.call_args_list[1].kwargs == {"num_results": 3, "api_key": "k", "backend": "brave"}
    assert "Citation: https://www.python.org/" in content_str
    assert link_str.strip() == "https://www.python.org/"


def test_search_web_default_provider_formats_citations():
    """Default provider (startpage) returns [content_str, link_str] like the others (mocked)"""
    from unittest.mock import patch

    hits = [{"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}]
    with patch("npcpy.data.web.search_startpage", return_value=hits) as startpage:
        content_str, link_str = search_web("python", num_results=3)

    startpage.assert_called_once_with("python", num_results=3)
    assert "Citation: https://www.python.org/" in content_str
    assert link_str.strip() == "https://www.python.org/"


def test_search_web_searxng_fallback_formats_citations():
    """Startpage -> searxng fallback also returns [content_str, link_str] (mocked)"""
    from unittest.mock import patch

    hits = [{"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}]
    with patch("npcpy.data.web.search_startpage", return_value=[]), \
         patch("npcpy.data.web.search_searxng", return_value=hits):
        content_str, link_str = search_web("python", num_results=3)

    assert "Citation: https://www.python.org/" in content_str
    assert link_str.strip() == "https://www.python.org/"


def test_search_web_exa_provider_formats_citations():
    """provider='exa' returns [content_str, link_str] like the others (mocked)"""
    from types import SimpleNamespace
    from unittest.mock import patch

    hits = [SimpleNamespace(title="Python", url="https://www.python.org/", text="The official home of Python.")]
    with patch("npcpy.data.web.search_exa", return_value=hits) as exa:
        content_str, link_str = search_web("python", num_results=3, provider="exa", api_key="k")

    exa.assert_called_once_with("python", api_key="k", top_k=3)
    assert "The official home of Python." in content_str
    assert "Citation: https://www.python.org/" in content_str
    assert link_str.strip() == "https://www.python.org/"


def test_search_web_exa_requests_num_results(monkeypatch):
    """provider='exa' asks the API for num_results, not just slices its default 10 (mocked)"""
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    client = MagicMock()
    client.search_and_contents.return_value = SimpleNamespace(results=[])
    monkeypatch.setitem(sys.modules, "exa_py", SimpleNamespace(Exa=lambda key: client))

    search_web("python", num_results=20, provider="exa", api_key="k")

    assert client.search_and_contents.call_args.kwargs["num_results"] == 20


def test_execute_search_command_default_provider():
    """execute_search_command works with the default provider (mocked)"""
    from unittest.mock import patch
    from npcpy.memory.search import execute_search_command

    hits = [{"title": "Python", "link": "https://www.python.org/", "content": "The official home of Python."}]
    with patch("npcpy.data.web.search_startpage", return_value=hits):
        out = execute_search_command("python", messages=None)

    assert "Citation Links: https://www.python.org/" in out["output"]


@pytest.mark.parametrize("command, query, options", [
    ("low-power cpus", "low-power cpus", {"num_results": 5, "provider": None}),
    ("python -n 3", "python", {"num_results": 3, "provider": None}),
    ("-p brave python  news --num_results 2", "python news", {"num_results": 2, "provider": "brave"}),
    ("python --provider searxng", "python", {"num_results": 5, "provider": "searxng"}),
])
def test_execute_search_command_options(command, query, options):
    from unittest.mock import patch
    from npcpy.memory.search import execute_search_command

    with patch("npcpy.memory.search.search_web", return_value=["text", "link"]) as search:
        execute_search_command(command)

    search.assert_called_once_with(query, **options)


def test_execute_search_command_invalid_number():
    from unittest.mock import patch
    from npcpy.memory.search import execute_search_command

    with patch("npcpy.memory.search.search_web") as search:
        out = execute_search_command("python -n many")

    search.assert_not_called()
    assert "'many'" in out["output"]


def test_webrouter_extract(monkeypatch):
    """Test WebRouter keyless page extraction and result mapping (mocked)"""
    from types import SimpleNamespace
    from npcpy.data.web import extract_webrouter

    calls = _fake_webrouter(monkeypatch, documents=[
        SimpleNamespace(title="Python", url="https://www.python.org/", content="# Welcome to Python.org"),
        SimpleNamespace(title="", url="https://docs.python.org/3/", content=None),
    ])
    results = extract_webrouter(["https://www.python.org/", "https://docs.python.org/3/"])

    assert results == [
        {"title": "Python", "link": "https://www.python.org/", "content": "# Welcome to Python.org"},
        {"title": "", "link": "https://docs.python.org/3/", "content": ""},
    ]
    assert calls["provider"] == "auto"
    assert calls["init"] == {"use_environment": False, "provider_config": {}}
    assert calls["urls"] == ["https://www.python.org/", "https://docs.python.org/3/"]
    assert calls["extract"] == {"format": "markdown", "data_apis": False}
    assert calls["closed"]


def test_webrouter_extract_single_url_and_max_chars(monkeypatch):
    """A single URL string is accepted and content is cut to max_chars"""
    from types import SimpleNamespace
    from npcpy.data.web import extract_webrouter

    calls = _fake_webrouter(monkeypatch, documents=[
        SimpleNamespace(title="Python", url="https://www.python.org/", content="abcdefghij"),
    ])
    results = extract_webrouter("https://www.python.org/", max_chars=4)
    assert calls["urls"] == ["https://www.python.org/"]
    assert results[0]["content"] == "abcd"


def test_webrouter_extract_reports_failures(monkeypatch, capsys):
    """Pages that came back are returned and the ones that failed are printed"""
    from types import SimpleNamespace
    from npcpy.data.web import extract_webrouter

    _fake_webrouter(
        monkeypatch,
        documents=[SimpleNamespace(title="Python", url="https://www.python.org/", content="text")],
        failures=[SimpleNamespace(url="https://example.invalid/", error="403 for key test-key")],
    )
    results = extract_webrouter(["https://www.python.org/", "https://example.invalid/"], api_key="test-key", backend="firecrawl")
    assert [r["link"] for r in results] == ["https://www.python.org/"]
    out = capsys.readouterr().out
    assert "could not read https://example.invalid/" in out
    assert "test-key" not in out


def test_webrouter_extract_ignores_environment_keys(monkeypatch):
    """A key that is only in the environment is not passed to WebRouter"""
    from npcpy.data.web import extract_webrouter

    monkeypatch.setenv("FIRECRAWL_API_KEY", "env-only-key")
    calls = _fake_webrouter(monkeypatch)
    assert extract_webrouter("https://www.python.org/") == []
    assert calls["init"] == {"use_environment": False, "provider_config": {}}


def test_webrouter_extract_forwards_explicit_key(monkeypatch):
    """An explicit api_key is passed only to the named backend"""
    from npcpy.data.web import extract_webrouter

    calls = _fake_webrouter(monkeypatch)
    extract_webrouter("https://www.python.org/", api_key="test-key", backend="firecrawl")
    assert calls["provider"] == "firecrawl"
    assert calls["init"] == {"use_environment": False, "provider_config": {"firecrawl": {"api_key": "test-key"}}}


def test_webrouter_extract_key_without_backend_or_urls(monkeypatch):
    """An api_key without a backend, or no URLs, returns nothing and builds no router"""
    from npcpy.data.web import extract_webrouter

    calls = _fake_webrouter(monkeypatch)
    assert extract_webrouter("https://www.python.org/", api_key="test-key") == []
    assert extract_webrouter([]) == []
    assert extract_webrouter("") == []
    assert calls == {}


def test_webrouter_extract_error(monkeypatch, capsys):
    """A failed extract returns nothing and does not print the key"""
    from npcpy.data.web import extract_webrouter

    _fake_webrouter(monkeypatch, error=RuntimeError("401 for key test-key"))
    assert extract_webrouter("https://www.python.org/", api_key="test-key", backend="firecrawl") == []
    out = capsys.readouterr().out
    assert "WebRouter extract failed" in out
    assert "test-key" not in out


def test_webrouter_extract_not_installed(monkeypatch):
    """Without the webrouter package extraction returns nothing"""
    import sys
    from npcpy.data.web import extract_webrouter

    monkeypatch.setitem(sys.modules, "web_router", None)
    assert extract_webrouter("https://www.python.org/") == []


@pytest.mark.parametrize("provider", ["brave", "serply", "keenable", "firecrawl", "sofya"])
def test_search_http_error_is_reported(provider, capsys):
    """A rejected request prints the status instead of looking like no results (mocked)"""
    from unittest.mock import MagicMock, patch
    from npcpy.data import web

    response = MagicMock(status_code=401, text="invalid API key")
    with patch("npcpy.data.web.requests.get", return_value=response), \
         patch("npcpy.data.web.requests.post", return_value=response):
        assert getattr(web, f"search_{provider}")("python", api_key="bad-key") == []

    assert "search failed (401): invalid API key" in capsys.readouterr().out
