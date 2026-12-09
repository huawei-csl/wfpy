"""Extractor
Reads text and gives the fields the prompt names as a dict, for a @task to use.
"""
from wfpy import Port, agent


@agent(
    prompt=(
        "Extract from the text in inputs.In a JSON object with exactly these keys: "
        '"title" (a string), "date" (YYYY-MM-DD) and "people" (a list of names). '
        "Use null for a field the text does not give. Do not guess."
    ),
    transport="acp",
    stateful=False,
)
class Extractor:
    """Name your keys in the prompt. The @task that reads the dict checks it."""

    class Ports:
        In = Port[str](direction="in")
        Data = Port[dict](direction="out")
