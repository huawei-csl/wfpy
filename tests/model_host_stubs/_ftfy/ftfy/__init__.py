"""A stand-in for ftfy: ``fix_text``, which diffusers' Wan modules call on
every prompt, as the text it is given (the prompts of the tests are
already clean)."""


def fix_text(text: str, **_options: object) -> str:
    return text
