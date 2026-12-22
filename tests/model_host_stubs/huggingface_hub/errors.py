"""A stand-in for ``huggingface_hub.errors``: the errors of a look into the
cache, in the real ones' hierarchy."""


class EntryNotFoundError(Exception):
    pass


class LocalEntryNotFoundError(FileNotFoundError, EntryNotFoundError):
    pass


class IncompleteSnapshotError(LocalEntryNotFoundError):
    pass
