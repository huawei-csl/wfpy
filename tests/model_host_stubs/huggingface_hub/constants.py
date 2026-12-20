"""A stand-in for ``huggingface_hub.constants``: the cache, found from the
variables the hub reads."""

import os

_cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
HF_HOME = os.path.expanduser(os.environ.get("HF_HOME") or os.path.join(_cache_home, "huggingface"))
HF_HUB_CACHE = os.environ.get("HF_HUB_CACHE") or os.path.join(HF_HOME, "hub")
