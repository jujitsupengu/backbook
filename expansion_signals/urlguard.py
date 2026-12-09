"""Which web addresses the program may read, and whether a site's robots file permits it.

Built-in library only. `is_safe_url` refuses anything but a public web address, and the opener
applies that to every redirect, so a public page cannot bounce the program onto a private one.
Every connection resolves the name once, checks that answer and connects to it, so a name cannot
answer public for the check and private for the connection.
"""

from __future__ import annotations

import http.client
import ipaddress
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser

USER_AGENT = "expansion_signals/0.1"
REQUEST_HEADERS = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}  # some sites answer 406 without Accept
ROBOTS_HEADERS = {"User-Agent": USER_AGENT, "Accept": "text/plain,*/*;q=0.8"}
TIMEOUT_SECONDS = 30
MAX_ROBOTS_BYTES = 1_000_000  # the largest robots file a real site needs is far smaller; a page a visitor names could be anything
ROBOTS_READ_SECONDS = 15  # a socket timeout bounds one read, so a site sending a byte at a time needs a limit on the whole
EMBEDS_IPV4 = tuple(ipaddress.ip_network(net) for net in ("64:ff9b::/96", "64:ff9b:1::/48", "::/96", "2002::/16", "2001::/32"))  # is_global says yes to these, and each can carry a private IPv4 address
MAX_ADDRESSES_TRIED = 3  # a name can list 50 dead addresses, each costing a whole timeout


def all_public(addresses: list[str]) -> bool:
    """True only when there is an address and every one is plainly public."""
    def public(address: str) -> bool:
        ip = ipaddress.ip_address(address.split("%")[0])
        return ip.is_global and not (ip.version == 6 and (ip.ipv4_mapped or any(ip in net for net in EMBEDS_IPV4)))

    return bool(addresses) and all(public(address) for address in addresses)


def read_limited(response, max_bytes: int, seconds: float | None = None) -> bytes:
    """Up to max_bytes, stopping with a TimeoutError if the whole read takes longer than seconds."""
    if seconds is None:
        return response.read(max_bytes)
    stop, parts, size = time.monotonic() + seconds, [], 0
    while size < max_bytes:
        if time.monotonic() > stop:
            raise TimeoutError("the page took too long to send")
        part = response.read1(min(65536, max_bytes - size))
        if not part:
            break
        parts.append(part)
        size += len(part)
    return b"".join(parts)


def is_safe_url(url: str) -> bool:
    """True only for http(s) on the standard ports, no credentials, every address public."""
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    if parts.username or parts.password or port not in (None, 80, 443):
        return False
    try:
        addresses = socket.getaddrinfo(parts.hostname, port or parts.scheme, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return False
    return all_public([info[4][0] for info in addresses])


def _public_socket(host: str, port: int, timeout: float | None) -> socket.socket:
    """A connection to an address this call checked, never to the name, which could answer differently the second time."""
    addresses = [info[4][0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    if not all_public(addresses):
        raise OSError("refused address")
    last_error: OSError | None = None
    for address in addresses[:MAX_ADDRESSES_TRIED]:
        try:
            return socket.create_connection((address, port), timeout)
        except OSError as exc:
            last_error = exc
    raise last_error


class _PublicHTTPConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock = _public_socket(self.host, self.port, self.timeout)


class _PublicHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        self.sock = self._context.wrap_socket(_public_socket(self.host, self.port, self.timeout), server_hostname=self.host)


class _PublicHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_PublicHTTPConnection, req)


class _PublicHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_PublicHTTPSConnection, req, context=self._context)


def public_opener(*handlers) -> urllib.request.OpenerDirector:
    """An opener that can connect only to addresses it has just checked. No proxy: through one, the check would be of the proxy and not the site."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _PublicHTTPHandler(), _PublicHTTPSHandler(), *handlers)


class _SafeRedirects(urllib.request.HTTPRedirectHandler):
    check_robots = False

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not is_safe_url(newurl):
            raise urllib.error.URLError(f"redirect to a refused address: {newurl}")
        if self.check_robots and not robots_allows(newurl):
            raise urllib.error.URLError(f"redirect to a page robots does not allow: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _SafePageRedirects(_SafeRedirects):
    check_robots = True


def build_safe_opener() -> urllib.request.OpenerDirector:
    """For reading pages: every redirect must be a public address that robots allows."""
    return public_opener(_SafePageRedirects())


_robots_by_origin: dict[str, urllib.robotparser.RobotFileParser] = {}
_unreadable_origins: set[str] = set()


def forget_robots() -> None:
    """A batch reads each robots file once. A server lives longer, so a passing failure or a changed file must not stay for its whole life."""
    _robots_by_origin.clear()
    _unreadable_origins.clear()


def _robots_for(url: str) -> urllib.robotparser.RobotFileParser:
    """The site's robots file, read once per site.

    A 404 or 410 means there is no file, which permits everything. Any other failure refuses
    everything and is recorded as unreadable: an unreadable file is not a permission.
    """
    parts = urllib.parse.urlsplit(url)
    origin = f"{parts.scheme}://{parts.netloc}"
    if origin in _robots_by_origin:
        return _robots_by_origin[origin]
    parser = urllib.robotparser.RobotFileParser(f"{origin}/robots.txt")
    request = urllib.request.Request(parser.url, headers=ROBOTS_HEADERS)
    try:
        if not is_safe_url(parser.url):
            raise urllib.error.URLError("refused address")
        with public_opener(_SafeRedirects()).open(request, timeout=TIMEOUT_SECONDS) as response:
            parser.parse(read_limited(response, MAX_ROBOTS_BYTES, ROBOTS_READ_SECONDS).decode("utf-8", "replace").splitlines())
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 410):
            parser.allow_all = True
        else:
            parser.disallow_all = True
            _unreadable_origins.add(origin)
    except (OSError, ValueError, http.client.HTTPException):
        parser.disallow_all = True
        _unreadable_origins.add(origin)
    _robots_by_origin[origin] = parser
    return parser


def robots_unreadable(url: str) -> bool:
    """True when the refusal came from a robots file we could not read, not from a rule in it."""
    _robots_for(url)
    parts = urllib.parse.urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}" in _unreadable_origins


def robots_allows(url: str, user_agent: str = USER_AGENT) -> bool:
    return _robots_for(url).can_fetch(user_agent, url)


def crawl_delay_for(url: str, user_agent: str = USER_AGENT) -> float | None:
    delay = _robots_for(url).crawl_delay(user_agent)
    return float(delay) if delay is not None else None
