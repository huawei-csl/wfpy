"""A stand-in for ``httpx2``, the hub's HTTP client: the errors it raises
when the hub cannot be reached, in its hierarchy, which the stand-in hub
raises as the real one lets them through."""


class HTTPError(Exception):
    pass


class RequestError(HTTPError):
    pass


class TransportError(RequestError):
    pass


class NetworkError(TransportError):
    pass


class ConnectError(NetworkError):
    pass
