"""A stand-in for peft, which diffusers loads a LoRA through: only its
presence counts (``diffusers.loaders.StableDiffusionXLLoraLoaderMixin``
refuses a LoRA without it). It is on the path of the stand-ins' hosts unless
a test leaves its folder out (``engines/diffusers/tests/test_generation_diffusers.py``)."""

__version__ = "0.22.0+stub"
