from typing import *


def split_neg_kwargs(kwargs: dict) -> Tuple[dict, dict]:
    """
    Split extra model kwargs into their positive- and negative-branch versions.

    A ``neg_<name>`` key overrides ``<name>`` on the unconditional branch only. This
    is what gives a scalar condition real classifier-free guidance: passing the same
    value to both branches makes it cancel out of ``pred_pos - pred_neg`` entirely.
    The prefix is always stripped, so no ``neg_*`` key can reach the model, where
    ``ElasticSLatFlowModel.forward`` would silently swallow it via ``**kwargs`` while
    ``SparseStructureFlowModel.forward`` would raise.
    """
    overrides = {key[len('neg_'):]: value for key, value in kwargs.items() if key.startswith('neg_')}
    pos = {key: value for key, value in kwargs.items() if not key.startswith('neg_')}
    neg = {**pos, **overrides}
    assert not any(key.startswith('neg_') for key in neg), \
        f"nested neg_ kwargs are not supported: {sorted(k for k in neg if k.startswith('neg_'))}"
    return pos, neg


class ClassifierFreeGuidanceSamplerMixin:
    """
    A mixin class for samplers that apply classifier-free guidance.
    """

    def _inference_model(
        self, model, x_t, t, cond, neg_cond, guidance_strength, guidance_rescale=0.0,
        face_guidance_strength=None, **kwargs,
    ):
        pos_kwargs, neg_kwargs = split_neg_kwargs(kwargs)
        if face_guidance_strength is not None:
            assert 'num_faces' in pos_kwargs and 'neg_num_faces' in kwargs, \
                'face guidance requires num_faces and explicit neg_num_faces'
            num_faces, neg_num_faces = pos_kwargs['num_faces'], neg_kwargs['num_faces']
            assert (num_faces > 0).all(), 'num_faces must be positive for face guidance'
            assert (neg_num_faces == 0).all(), 'neg_num_faces must be zero for face guidance'

        if face_guidance_strength is None or face_guidance_strength == guidance_strength:
            if guidance_strength == 1:
                return super()._inference_model(model, x_t, t, cond, **pos_kwargs)
            elif guidance_strength == 0:
                return super()._inference_model(model, x_t, t, neg_cond, **neg_kwargs)
            pred_pos = super()._inference_model(model, x_t, t, cond, **pos_kwargs)
            pred_neg = super()._inference_model(model, x_t, t, neg_cond, **neg_kwargs)
            pred = guidance_strength * pred_pos + (1 - guidance_strength) * pred_neg
        else:
            # Point-first CFG: v00 + sP * (vP0 - v00) + sN * (vPN - vP0).
            point_kwargs = {**pos_kwargs, 'num_faces': neg_kwargs['num_faces']}
            pred_point = super()._inference_model(model, x_t, t, cond, **point_kwargs)
            pred = (guidance_strength - face_guidance_strength) * pred_point
            if guidance_strength != 1:
                pred_neg = super()._inference_model(model, x_t, t, neg_cond, **neg_kwargs)
                pred = pred + (1 - guidance_strength) * pred_neg
            if face_guidance_strength != 0:
                pred_pos = super()._inference_model(model, x_t, t, cond, **pos_kwargs)
                pred = pred + face_guidance_strength * pred_pos
            else:
                pred_pos = pred_point

        # CFG rescale, using P0 as the reference when face guidance is zero.
        if guidance_rescale > 0:
            x_0_pos = self._pred_to_xstart(x_t, t, pred_pos)
            x_0_cfg = self._pred_to_xstart(x_t, t, pred)
            std_pos = x_0_pos.std(dim=list(range(1, x_0_pos.ndim)), keepdim=True)
            std_cfg = x_0_cfg.std(dim=list(range(1, x_0_cfg.ndim)), keepdim=True)
            x_0_rescaled = x_0_cfg * (std_pos / std_cfg)
            x_0 = guidance_rescale * x_0_rescaled + (1 - guidance_rescale) * x_0_cfg
            pred = self._xstart_to_pred(x_t, t, x_0)

        return pred
