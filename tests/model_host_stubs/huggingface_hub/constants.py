"""A stand-in for ``huggingface_hub.constants``: the cache, found from the
variables the hub reads."""

import os

try:
    import pwd

    _theirs = os.path.join(pwd.getpwuid(os.getuid()).pw_dir, ".cache", "huggingface")
except (ImportError, KeyError):  # Windows, or a user the system has no entry of
    _theirs = ""

_cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
HF_HOME = os.path.expanduser(os.environ.get("HF_HOME") or os.path.join(_cache_home, "huggingface"))
HF_HUB_CACHE = os.environ.get("HF_HUB_CACHE") or os.path.join(HF_HOME, "hub")
# A process with no HOME finds the home of whoever runs the tests all the same (`pwd`), and its
# models are not for a stand-in to add to: refused before anything is written there.
if _theirs and os.path.realpath(HF_HUB_CACHE).startswith(os.path.realpath(_theirs) + os.sep):
    raise RuntimeError(
        f"a test would have the stand-in hub use the cache of whoever runs it, {HF_HUB_CACHE}: "
        "its process has none of the variables that tests/conftest.py sets"
    )
# Read at import, as the hub reads it: a download over plain HTTP, never Xet.
HF_HUB_DISABLE_XET = os.environ.get("HF_HUB_DISABLE_XET", "").upper() in {"1", "ON", "YES", "TRUE"}
# Read at import, as the hub reads it: no request is made.
HF_HUB_OFFLINE = os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}
