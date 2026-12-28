"""A stand-in for ``diffusers.pipelines.auto_pipeline``: the tables by which
the auto pipelines make a class of a model's family, and the look-up
``AutoPipelineForText2Image.from_pretrained`` and ``from_pipe`` make in
them (``_get_task_class``), as diffusers 0.43 writes it: a class is found
by its family, the family by the name of any class of it."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import diffusers as _d

AUTO_TEXT2IMAGE_PIPELINES_MAPPING = OrderedDict(
    [
        ("stable-diffusion-xl", _d.StableDiffusionXLPipeline),
        ("stub-without-callback", _d.StubPipelineWithoutCallback),
        ("stub-without-factor", _d.StubPipelineWithoutFactor),
        ("stub-without-negative", _d.StubPipelineWithoutNegative),
    ]
)
AUTO_IMAGE2IMAGE_PIPELINES_MAPPING = OrderedDict(
    [("stable-diffusion-xl", _d.StableDiffusionXLImg2ImgPipeline)]
)
AUTO_INPAINT_PIPELINES_MAPPING = OrderedDict(
    [("stable-diffusion-xl", _d.StableDiffusionXLInpaintPipeline)]
)
AUTO_TEXT2VIDEO_PIPELINES_MAPPING = OrderedDict(
    [("cogvideox", _d.CogVideoXPipeline), ("wan", _d.WanPipeline), ("ltx", _d.LTXPipeline)]
)
AUTO_IMAGE2VIDEO_PIPELINES_MAPPING = OrderedDict(
    [("cogvideox", _d.CogVideoXImageToVideoPipeline), ("wan-i2v", _d.WanImageToVideoPipeline)]
)
SUPPORTED_TASKS_MAPPINGS = [
    AUTO_TEXT2IMAGE_PIPELINES_MAPPING,
    AUTO_IMAGE2IMAGE_PIPELINES_MAPPING,
    AUTO_INPAINT_PIPELINES_MAPPING,
    AUTO_TEXT2VIDEO_PIPELINES_MAPPING,
    AUTO_IMAGE2VIDEO_PIPELINES_MAPPING,
]


def _get_model(pipeline_class_name: str) -> str | None:
    for task_mapping in SUPPORTED_TASKS_MAPPINGS:
        for model_name, pipeline in task_mapping.items():
            if pipeline.__name__ == pipeline_class_name:
                return model_name
    return None


def _get_task_class(
    mapping: Any, pipeline_class_name: str, throw_error_if_not_exist: bool = True
) -> Any:
    model_name = _get_model(pipeline_class_name)

    if model_name is not None:
        task_class = mapping.get(model_name, None)
        if task_class is not None:
            return task_class

    if throw_error_if_not_exist:
        raise ValueError(
            f"AutoPipeline can't find a pipeline linked to {pipeline_class_name} for {model_name}"
        )
    return None
