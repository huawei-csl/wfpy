# wfpy-diffusers

The engine of [wfpy](https://github.com/huawei-csl/wfpy) that runs
[diffusers](https://github.com/huggingface/diffusers) models. With it, an agent of a wfpy
workflow makes pictures, video or sound on your own machine.

## Install

To run the models on the Python that runs wfpy:

```bash
python -m pip install 'wfpy[local]'
```

That brings this package and its libraries, but PyTorch: take the build for your card from
<https://pytorch.org>.

To run them on another Python, which has the libraries, install this package alone beside wfpy,
and name that Python in `.wfpy/connectors.toml`:

```bash
python -m pip install 'wfpy[diffusers]'
```

```toml
[hosts.default]
python = "/path/to/another/python"
```

Each of the two brings this package at wfpy's own version, and `python -m pip install -U` with the
same name upgrades both.

## Use

An agent names a model of the Hugging Face hub, or a folder of yours:

```python
from wfpy import File, Port, agent


@agent(transport="local", model="stabilityai/stable-diffusion-xl-base-1.0")
class Painter:
    """A picture of what the text says."""

    class Ports:
        Text = Port[str](direction="in")
        Picture = Port[File](direction="out", ext=".png")
```

`wfpy models pull NAME` downloads a model. wfpy's README says the rest.

`wfpy engines check diffusers` says whether the libraries are there.
