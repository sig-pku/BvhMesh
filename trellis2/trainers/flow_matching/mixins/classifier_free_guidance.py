import torch
import numpy as np
from ....utils.general_utils import dict_foreach
from ....pipelines import samplers


class ClassifierFreeGuidanceMixin:
    def __init__(self, *args, p_uncond: float = 0.1, p_uncond_face_count: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.p_uncond = p_uncond
        self.p_uncond_face_count = p_uncond_face_count

    def sample_mask(self, batch_size: int) -> np.ndarray:
        """
        Decide which instances of the batch have their main condition dropped.

        Sampled here rather than inside ``get_cond`` so the same decision can also
        drive the face-count dropout, keeping the joint "nothing is conditioned"
        state in-distribution for two-branch guidance. Always returns a full-length
        array (all False when ``p_uncond == 0``) so the independent face-count
        dropout still applies.
        """
        if self.p_uncond <= 0:
            return np.zeros(batch_size, dtype=bool)
        return np.random.rand(batch_size) < self.p_uncond

    def drop_face_count(self, num_faces, mask: np.ndarray):
        """
        Replace the target face count with the null sentinel (0) on some instances.

        Dropped whenever the main condition is dropped, so ``(no shape, no count)``
        -- the negative branch used at inference -- is a state the model has seen.
        Additionally dropped independently with probability ``p_uncond_face_count``,
        which produces ``(shape, no count)`` and leaves the door open to three-branch
        dual guidance later without retraining.

        ``None`` in, ``None`` out, so trainers without a face count need no branching.
        """
        if num_faces is None:
            return None
        drop = mask | (np.random.rand(len(mask)) < self.p_uncond_face_count)
        drop = torch.as_tensor(drop, device=num_faces.device, dtype=torch.bool)
        return torch.where(drop, torch.zeros_like(num_faces), num_faces)

    def get_cond(self, cond, neg_cond=None, mask=None, **kwargs):
        """
        Get the conditioning data.
        """
        assert neg_cond is not None, "neg_cond must be provided for classifier-free guidance" 

        if self.p_uncond > 0:
            # randomly drop the class label
            def select(cond, neg_cond, mask):
                if isinstance(cond, torch.Tensor):
                    mask = torch.as_tensor(mask, device=cond.device, dtype=torch.bool).reshape(-1, *[1] * (cond.ndim - 1))
                    return torch.where(mask, neg_cond, cond)
                elif isinstance(cond, list):
                    return [nc if m else c for c, nc, m in zip(cond, neg_cond, mask)]
                else:
                    raise ValueError(f"Unsupported type of cond: {type(cond)}")

            mask = mask.tolist()
            if not isinstance(cond, dict):
                cond = select(cond, neg_cond, mask)
            else:
                cond = dict_foreach([cond, neg_cond], lambda x: select(x[0], x[1], mask))
    
        return cond

    def get_inference_cond(self, cond, neg_cond=None, **kwargs):
        """
        Get the conditioning data for inference.
        """
        assert neg_cond is not None, "neg_cond must be provided for classifier-free guidance"
        if 'num_faces' in kwargs:
            # The negative branch gets the null count, so guidance amplifies the face
            # count instead of cancelling it out.
            kwargs['neg_num_faces'] = torch.zeros_like(kwargs['num_faces'])
        return {'cond': cond, 'neg_cond': neg_cond, **kwargs}
    
    def get_sampler(self, **kwargs) -> samplers.FlowEulerCfgSampler:
        """
        Get the sampler for the diffusion process.
        """
        return samplers.FlowEulerCfgSampler(self.sigma_min)
