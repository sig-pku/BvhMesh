from typing import *
from .components import ImageConditionedMixin, PointConditionedMixin, FaceCountConditionedMixin
from .structured_latent import SLatVisMixin, SLat


class SLatShapeVisMixin(SLatVisMixin):
    pass
    
    
class SLatShape(SLatShapeVisMixin, SLat):
    """
    structured latent for shape generation
    
    Args:
        roots (str): path to the dataset
        resolution (int): resolution of the shape
        min_aesthetic_score (float): minimum aesthetic score
        max_tokens (int): maximum number of tokens
        latent_key (str): key of the latent to be used
        normalization (dict): normalization stats
        octbvh_dec_path (str): path to the OctBVH VAE log directory
        octbvh_dec_ckpt (str): OctBVH VAE checkpoint name
    """
    def __init__(self,
        roots: str,
        *,
        resolution: int,
        min_aesthetic_score: float = 5.0,
        max_tokens: int = 32768,
        normalization: Optional[dict] = None,
        filelist: Optional[str] = None,
        octbvh_dec_path: Optional[str] = None,
        octbvh_dec_ckpt: Optional[str] = None,
    ):
        super().__init__(
            roots,
            min_aesthetic_score=min_aesthetic_score,
            max_tokens=max_tokens,
            latent_key='shape_latent',
            normalization=normalization,
            filelist=filelist,
            octbvh_dec_path=octbvh_dec_path,
            octbvh_dec_ckpt=octbvh_dec_ckpt,
        )
        self.resolution = resolution


class ImageConditionedSLatShape(ImageConditionedMixin, SLatShape):
    """
    Image conditioned structured latent for shape generation
    """
    pass


class PointConditionedSLatShape(PointConditionedMixin, SLatShape):
    """Point-cloud-conditioned structured shape latent dataset."""
    pass


class ImageConditionedFaceCountSLatShape(
        ImageConditionedMixin, FaceCountConditionedMixin, SLatShape):
    """Image-conditioned structured shape latent dataset with a target face count."""
    pass


class PointConditionedFaceCountSLatShape(
        PointConditionedMixin, FaceCountConditionedMixin, SLatShape):
    """Point-cloud-conditioned structured shape latent dataset with a target face count."""
    pass
