import asyncio
import re
import time
from html.parser import HTMLParser
from typing import Callable, Coroutine, Optional

import httpx
import pymupdf
from bs4 import BeautifulSoup, Comment
from markdownify import markdownify
from zav.common import url_safety
from zav.common.url_safety import CrawlBlocked, ResolveHost
from zav.logging import logger

_MAX_IMAGE_SRC_LENGTH = 200
_DEFAULT_MAX_RESPONSE_BYTES = 5 * 1024 * 1024
_DEFAULT_MAX_PDF_BYTES = 20 * 1024 * 1024
_DEFAULT_MAX_PDF_PAGES = 50
_DEFAULT_MAX_PDF_CHARS = 200_000
_MAX_REDIRECT_HOPS = 5
_FETCHED_CONTENT_TAG_RE = re.compile(r"</?fetched_content", re.IGNORECASE)

_REASON_TO_OUTCOME = {
    "blocked_oast": "blocked_oast",
    "too_many_redirects": "blocked_redirect",
    "unsupported_type": "blocked_type",
    "body_too_large": "blocked_size",
}


def _is_image_src_usable(src: Optional[str]) -> bool:
    if not src:
        return False
    if src.startswith("data:image/"):
        return False
    if src.startswith("blob:"):
        return False
    if len(src) > _MAX_IMAGE_SRC_LENGTH:
        return False
    if src.endswith(".svg"):
        return False
    return True


def _format_image_marker(attrs_dict: dict[str, str]) -> Optional[str]:
    src = attrs_dict.get("src")
    if not _is_image_src_usable(src):
        return None
    parts = [f"Image src: {src}"]
    if alt := attrs_dict.get("alt"):
        parts.append(f"alt: {alt}")
    if title := attrs_dict.get("title"):
        parts.append(f"title: {title}")
    return "[" + " - ".join(parts) + "]"


class _HTMLToTextParser(HTMLParser):
    BLOCK_TAGS = frozenset(
        {
            "p",
            "div",
            "br",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "li",
            "tr",
            "blockquote",
            "pre",
            "section",
            "article",
            "header",
            "footer",
            "nav",
            "table",
            "thead",
            "tbody",
            "hr",
        }
    )
    SKIP_TAGS = frozenset(
        {
            "script",
            "style",
            "noscript",
            "iframe",
            "frame",
            "object",
            "embed",
            "svg",
            "math",
            "template",
            "form",
        }
    )

    def __init__(
        self, *, include_images: bool = False, collapse_whitespace: bool = False
    ) -> None:
        super().__init__()
        self._pieces: list[str] = []
        self._skip = False
        self._pre_depth = 0
        self._include_images = include_images
        self._collapse_whitespace = collapse_whitespace

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "pre":
            self._pre_depth += 1
        if tag in self.SKIP_TAGS:
            self._skip = True
        elif tag in self.BLOCK_TAGS:
            self._pieces.append("\n")
        elif self._include_images and tag == "img":
            marker = _format_image_marker(dict(attrs))
            if marker:
                self._pieces.append(f"\n{marker}\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "pre" and self._pre_depth:
            self._pre_depth -= 1
        if tag in self.SKIP_TAGS:
            self._skip = False
        elif tag in self.BLOCK_TAGS:
            self._pieces.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._pre_depth or not self._collapse_whitespace:
            self._pieces.append(data)
            return
        text = re.sub(r"\s+", " ", data)
        if not self._pieces or self._pieces[-1].endswith("\n"):
            text = text.lstrip()
        if text:
            self._pieces.append(text)

    def get_text(self) -> str:
        raw = "".join(self._pieces)
        if self._collapse_whitespace:
            raw = "\n".join(line.rstrip(" \t") for line in raw.split("\n"))
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


LLMExtractor = Callable[[str, str], Coroutine[None, None, str]]


class _TTLCache:
    __slots__ = ("__max_size", "__ttl", "__entries")

    def __init__(self, max_size: int, ttl_seconds: float) -> None:
        self.__max_size = max_size
        self.__ttl = ttl_seconds
        self.__entries: dict[str, tuple] = {}

    def get(self, key: str) -> Optional[str]:
        if self.__max_size <= 0:
            return None
        entry = self.__entries.get(key)
        if entry is None:
            return None
        content, created_at = entry
        if time.monotonic() - created_at > self.__ttl:
            del self.__entries[key]
            return None
        return content

    def put(self, key: str, content: str) -> None:
        if self.__max_size <= 0:
            return
        self.__evict_expired()
        if len(self.__entries) >= self.__max_size and key not in self.__entries:
            oldest = min(self.__entries, key=lambda k: self.__entries[k][1])
            del self.__entries[oldest]
        self.__entries[key] = (content, time.monotonic())

    def __evict_expired(self) -> None:
        now = time.monotonic()
        expired = [k for k, (_, ts) in self.__entries.items() if now - ts > self.__ttl]
        for k in expired:
            del self.__entries[k]


_REMOVE_TAGS = [
    "script",
    "style",
    "noscript",
    "link",
    "meta",
    "iframe",
    "frame",
    "object",
    "embed",
    "svg",
    "math",
    "template",
    "form",
    "input",
]
_DROP_ATTRS = frozenset({"style", "srcdoc"})

_DEFAULT_ALLOWED_CONTENT_TYPES = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
        "text/plain",
        "application/xml",
        "text/xml",
        "application/atom+xml",
        "application/rss+xml",
        "application/pdf",
    }
)

_XML_CONTENT_TYPES = frozenset(
    {
        "application/xml",
        "text/xml",
        "application/atom+xml",
        "application/rss+xml",
    }
)

_EXTENSION_CONTENT_TYPES = {
    ".html": "text/html",
    ".htm": "text/html",
    ".xhtml": "application/xhtml+xml",
    ".txt": "text/plain",
    ".xml": "application/xml",
    ".atom": "application/atom+xml",
    ".rss": "application/rss+xml",
    ".pdf": "application/pdf",
}


def _sniff_content_type(body: bytes) -> Optional[str]:
    head = body[:1024].lstrip()
    if head.startswith(b"%PDF-"):
        return "application/pdf"
    lowered = head[:512].lower()
    if lowered.startswith(b"<?xml"):
        return "application/xml"
    if lowered.startswith(b"<!doctype html") or lowered.startswith(b"<html"):
        return "text/html"
    return None


def _extension_content_type(url: str) -> Optional[str]:
    path = httpx.URL(url).path.lower()
    for ext, media_type in _EXTENSION_CONTENT_TYPES.items():
        if path.endswith(ext):
            return media_type
    return None


def _resolve_content_type(content_type: str, body: bytes, url: str) -> Optional[str]:
    declared = content_type.split(";")[0].strip().lower() or None
    sniffed = _sniff_content_type(body)
    # Magic bytes win over the declared type for PDF/HTML so a PDF mislabelled
    # as HTML (or vice versa) is routed by its real bytes.
    if sniffed in ("application/pdf", "text/html") and declared in (
        "application/pdf",
        "text/html",
    ):
        return sniffed
    if declared:
        return declared
    if sniffed:
        return sniffed
    return _extension_content_type(url)


def _sanitize_html(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()
    for tag in soup.find_all(_REMOVE_TAGS):
        tag.decompose()
    for tag in soup.find_all(True):
        for attr in list(tag.attrs):
            lowered = attr.lower()
            if lowered.startswith("on") or lowered in _DROP_ATTRS:
                del tag.attrs[attr]
    return str(soup)


def parse_html(
    html: str,
    *,
    as_markdown: bool = False,
    is_xml: bool = False,
    include_images: bool = False,
) -> str:
    if is_xml:
        # XML feeds (e.g. Atom/RSS) have no HTML boilerplate; skip
        # BeautifulSoup to avoid XMLParsedAsHTMLWarning and the lxml dep.
        parser = _HTMLToTextParser()
        parser.feed(html)
        return parser.get_text()
    if as_markdown:
        return markdownify(_sanitize_html(html), heading_style="ATX").strip()
    parser = _HTMLToTextParser(include_images=include_images, collapse_whitespace=True)
    parser.feed(html)
    return parser.get_text()


class WebPageCrawler:
    def __init__(
        self,
        *,
        headers: Optional[dict[str, str]] = None,
        max_content_chars: Optional[int] = None,
        output_markdown: bool = False,
        include_images: bool = False,
        llm_extractor: Optional[LLMExtractor] = None,
        cache_max_size: int = 0,
        cache_ttl_seconds: float = 900.0,
        timeout_seconds: Optional[float] = None,
        upgrade_to_https: bool = False,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        blocked_hostnames: Optional[list[str]] = None,
        allowed_ports: Optional[set[int]] = None,
        allowed_hostnames: Optional[list[str]] = None,
        resolve_host: Optional[ResolveHost] = None,
        max_response_bytes: int = _DEFAULT_MAX_RESPONSE_BYTES,
        allowed_content_types: Optional[list[str]] = None,
        max_pdf_bytes: int = _DEFAULT_MAX_PDF_BYTES,
        max_pdf_pages: int = _DEFAULT_MAX_PDF_PAGES,
        max_pdf_chars: int = _DEFAULT_MAX_PDF_CHARS,
        untrusted_content_envelope: bool = True,
    ) -> None:
        self.__headers = headers
        self.__max_content_chars = max_content_chars
        self.__output_markdown = output_markdown
        self.__include_images = include_images
        self.__llm_extractor = llm_extractor
        self.__timeout_seconds = timeout_seconds
        self.__upgrade_to_https = upgrade_to_https
        self.__cache = _TTLCache(cache_max_size, cache_ttl_seconds)
        self.__transport = transport
        self.__resolve_host = resolve_host or url_safety.resolve_host
        self.__policy = url_safety.UrlPolicy(
            allowed_ports=frozenset(allowed_ports or url_safety.DEFAULT_ALLOWED_PORTS),
            blocked_suffixes=(
                url_safety.BLOCKED_SUFFIXES
                + (tuple(blocked_hostnames) if blocked_hostnames else ())
            ),
            allowed_hostnames=tuple(allowed_hostnames) if allowed_hostnames else None,
        )
        self.__max_response_bytes = max_response_bytes
        self.__allowed_content_types: frozenset[str] = (
            frozenset(ct.lower() for ct in allowed_content_types)
            if allowed_content_types is not None
            else _DEFAULT_ALLOWED_CONTENT_TYPES
        )
        self.__max_pdf_bytes = max_pdf_bytes
        self.__max_pdf_pages = max_pdf_pages
        self.__max_pdf_chars = max_pdf_chars
        self.__untrusted_content_envelope = untrusted_content_envelope

    async def crawl(
        self,
        url: str,
        *,
        prompt: Optional[str] = None,
    ) -> str:
        started = time.monotonic()
        try:
            url = await self.__prepare_url(url)

            cache_key = f"{url}|{prompt or ''}"
            if cached := self.__cache.get(cache_key):
                return cached

            final_url, status, content_type, body = await self.__fetch(url)
            content, resolved_type, truncated = await self.__decode_and_parse(
                final_url, content_type, body
            )
        except CrawlBlocked as e:
            self.__log_outcome(
                _REASON_TO_OUTCOME.get(e.reason, "blocked_ssrf"),
                url=url,
                block_reason=e.reason,
                duration_ms=self.__elapsed_ms(started),
            )
            raise
        except Exception as e:
            self.__log_outcome(
                "parser_error",
                url=url,
                block_reason=type(e).__name__,
                duration_ms=self.__elapsed_ms(started),
            )
            raise

        if self.__max_content_chars and len(content) > self.__max_content_chars:
            content = content[: self.__max_content_chars]
            truncated = True

        if prompt and self.__llm_extractor:
            try:
                content = await self.__llm_extractor(content, prompt)
            except Exception as e:
                logger.warning(f"LLM extraction failed for {url}, returning raw: {e}")

        if self.__untrusted_content_envelope:
            content = self.__envelope_wrap(
                content,
                url=final_url,
                content_type=resolved_type,
                truncated=truncated,
            )

        self.__log_outcome(
            "fetched",
            url=url,
            final_url=final_url,
            status=status,
            content_type=resolved_type,
            bytes_read=len(body),
            truncated=truncated,
            duration_ms=self.__elapsed_ms(started),
        )
        self.__cache.put(cache_key, content)
        return content

    @staticmethod
    def __elapsed_ms(started: float) -> int:
        return int((time.monotonic() - started) * 1000)

    def __log_outcome(
        self,
        outcome: str,
        *,
        url: str,
        final_url: Optional[str] = None,
        status: Optional[int] = None,
        content_type: Optional[str] = None,
        bytes_read: int = 0,
        truncated: bool = False,
        block_reason: Optional[str] = None,
        duration_ms: int = 0,
    ) -> None:
        logger.info(
            "web_fetch",
            extra={
                "outcome": outcome,
                "url": url,
                "final_url": final_url,
                "status": status,
                "content_type": content_type,
                "bytes_read": bytes_read,
                "truncated": truncated,
                "block_reason": block_reason,
                "duration_ms": duration_ms,
            },
        )

    async def safe_crawl(
        self,
        url: str,
        *,
        prompt: Optional[str] = None,
        request_timeout: Optional[float] = None,
    ) -> Optional[str]:
        effective_timeout = request_timeout or self.__timeout_seconds
        started = time.monotonic()
        try:
            if effective_timeout:
                return await asyncio.wait_for(
                    self.crawl(url, prompt=prompt),
                    timeout=effective_timeout,
                )
            return await self.crawl(url, prompt=prompt)
        except asyncio.TimeoutError:
            self.__log_outcome(
                "timeout",
                url=url,
                block_reason="timeout",
                duration_ms=self.__elapsed_ms(started),
            )
            return None
        except Exception as e:
            logger.debug(f"Error crawling URL {url}: {e}")
            return None

    async def __prepare_url(self, url: str) -> str:
        if self.__upgrade_to_https and url.startswith("http://"):
            url = "https://" + url[len("http://") :]
        return self.__policy.validate(url).url

    async def __fetch(self, url: str) -> tuple[str, int, str, bytes]:
        timeout = (
            httpx.Timeout(self.__timeout_seconds) if self.__timeout_seconds else None
        )
        # The transport validates and resolves every hop (redirects included)
        # and pins each direct one to the checked address, so httpx follows
        # redirects on its own. When a transport is injected the caller owns
        # connection safety, so resolution and pinning are skipped and only URL
        # validation runs.
        transport = url_safety.SafeAsyncTransport(
            resolve_host=self.__resolve_host,
            inner=self.__transport,
            policy=self.__policy,
            resolve_and_pin=self.__transport is None,
        )
        async with httpx.AsyncClient(
            transport=transport, max_redirects=_MAX_REDIRECT_HOPS
        ) as client:
            try:
                async with client.stream(
                    "GET",
                    url,
                    headers=self.__headers,
                    timeout=timeout,
                    follow_redirects=True,
                ) as response:
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "")
                    cap = self.__size_cap_for(content_type, str(response.url))
                    body = await self.__read_body(response, cap)
                    return (
                        str(response.url),
                        response.status_code,
                        content_type,
                        body,
                    )
            except httpx.TooManyRedirects:
                raise CrawlBlocked("too_many_redirects")

    def __size_cap_for(self, content_type: str, url: str) -> int:
        declared = content_type.split(";")[0].strip().lower()
        if declared == "application/pdf" or _extension_content_type(url) == (
            "application/pdf"
        ):
            return self.__max_pdf_bytes
        return self.__max_response_bytes

    async def __read_body(self, response: httpx.Response, cap: int) -> bytes:
        declared = response.headers.get("content-length")
        if declared is not None:
            try:
                if int(declared) > cap:
                    raise CrawlBlocked("body_too_large")
            except ValueError:
                pass
        chunks: list[bytes] = []
        total = 0
        async for chunk in response.aiter_bytes():
            total += len(chunk)
            if total > cap:
                raise CrawlBlocked("body_too_large")
            chunks.append(chunk)
        return b"".join(chunks)

    async def __decode_and_parse(
        self, url: str, content_type: str, body: bytes
    ) -> tuple[str, str, bool]:
        resolved_type = _resolve_content_type(content_type, body, url)
        if resolved_type is None or resolved_type not in self.__allowed_content_types:
            raise CrawlBlocked("unsupported_type")
        if resolved_type == "application/pdf":
            text, truncated = await self.__parse_pdf(body)
            return text, resolved_type, truncated
        charset = "utf-8"
        for part in content_type.split(";")[1:]:
            key, _, value = part.strip().partition("=")
            if key.strip().lower() == "charset" and value:
                charset = value.strip().strip('"').strip("'")
        try:
            text = body.decode(charset, errors="replace")
        except LookupError:
            text = body.decode("utf-8", errors="replace")
        if resolved_type == "text/plain":
            return text, resolved_type, False
        parsed = parse_html(
            text,
            as_markdown=self.__output_markdown,
            is_xml=resolved_type in _XML_CONTENT_TYPES,
            include_images=self.__include_images,
        )
        return parsed, resolved_type, False

    async def __parse_pdf(self, body: bytes) -> tuple[str, bool]:
        if len(body) > self.__max_pdf_bytes:
            raise CrawlBlocked("body_too_large")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.__extract_pdf_text, body)

    def __extract_pdf_text(self, body: bytes) -> tuple[str, bool]:
        pieces: list[str] = []
        total = 0
        with pymupdf.open(stream=body, filetype="pdf") as doc:
            page_limit = min(doc.page_count, self.__max_pdf_pages)
            truncated = doc.page_count > page_limit
            for index in range(page_limit):
                page = doc[index]
                text = page.get_text("text")  # type: ignore
                remaining = self.__max_pdf_chars - total
                if len(text) >= remaining:
                    pieces.append(text[:remaining])
                    truncated = True
                    break
                pieces.append(text)
                total += len(text)
        return "\n\n".join(pieces), truncated

    def __envelope_wrap(
        self, text: str, *, url: str, content_type: str, truncated: bool
    ) -> str:
        escaped = _FETCHED_CONTENT_TAG_RE.sub(
            lambda match: "&lt;" + match.group(0)[1:], text
        )
        escaped_url = _FETCHED_CONTENT_TAG_RE.sub(
            lambda match: "&lt;" + match.group(0)[1:], url
        )
        escaped_type = _FETCHED_CONTENT_TAG_RE.sub(
            lambda match: "&lt;" + match.group(0)[1:], content_type
        )
        return (
            f'<fetched_content url="{escaped_url}" content_type="{escaped_type}" '
            f'truncated="{str(truncated).lower()}">\n'
            f"{escaped}\n"
            "</fetched_content>"
        )
