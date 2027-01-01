"""A stand-in for ``huggingface_hub.errors``: the errors of a look into the
cache and of the hub's answers, in the real ones' hierarchy."""


class EntryNotFoundError(Exception):
    pass


class LocalEntryNotFoundError(FileNotFoundError, EntryNotFoundError):
    pass


class IncompleteSnapshotError(LocalEntryNotFoundError):
    pass


class HfHubHTTPError(OSError):
    """An answer of the hub that is an HTTP error."""


class RepositoryNotFoundError(HfHubHTTPError):
    pass


class GatedRepoError(RepositoryNotFoundError):
    pass


class RevisionNotFoundError(HfHubHTTPError):
    pass


class OfflineModeIsEnabled(ConnectionError):
    pass
