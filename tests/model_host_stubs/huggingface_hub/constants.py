"""A stand-in for ``huggingface_hub.constants``: the cache, found from the
variables the hub reads."""

import os

_cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
HF_HOME = os.path.expanduser(os.environ.get("HF_HOME") or os.path.join(_cache_home, "huggingface"))
HF_HUB_CACHE = os.environ.get("HF_HUB_CACHE") or os.path.join(HF_HOME, "hub")
# Read at import, as the hub reads it: a download over plain HTTP, never Xet.
HF_HUB_DISABLE_XET = os.environ.get("HF_HUB_DISABLE_XET", "").upper() in {"1", "ON", "YES", "TRUE"}
# Read at import, as the hub reads it: no request is made.
HF_HUB_OFFLINE = os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}
