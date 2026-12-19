from typing import *


class GuidanceIntervalSamplerMixin:
    """
    A mixin class for samplers that apply classifier-free guidance with interval.
    """

    def _inference_model(
        self, model, x_t, t, cond, guidance_strength, guidance_interval, face_guidance_strength=None, **kwargs,
    ):
        if not guidance_interval[0] <= t <= guidance_interval[1]:
            guidance_strength = 1
            if face_guidance_strength is not None:
                face_guidance_strength = 1
        return super()._inference_model(
            model, x_t, t, cond, guidance_strength=guidance_strength,
            face_guidance_strength=face_guidance_strength, **kwargs,
        )
