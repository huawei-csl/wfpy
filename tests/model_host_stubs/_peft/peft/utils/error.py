"""A stand-in for ``peft.utils.error``: the error of an adapter none of
whose layers is in the model, in the real one's hierarchy."""


class PeftError(Exception):
    pass


class NoMatchingPeftModuleError(PeftError, ValueError):
    pass
