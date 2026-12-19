from typing import *
import os
import copy
import math
import functools
from contextlib import nullcontext
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
import numpy as np
from easydict import EasyDict as edict
from torchvision.utils import save_image as tv_save_image

from ...modules import sparse as sp
from ...utils.general_utils import dict_reduce
from ...utils.data_utils import recursive_to_device, cycle, BalancedResumableSampler
from .flow_matching import FlowMatchingTrainer
from .mixins.classifier_free_guidance import ClassifierFreeGuidanceMixin
from .mixins.image_conditioned import ImageConditionedMixin, MultiImageConditionedMixin
from .mixins.point_conditioned import PointConditionedMixin


class SparseFlowMatchingTrainer(FlowMatchingTrainer):
    """
    Trainer for sparse diffusion model with flow matching objective.
    
    Args:
        models (dict[str, nn.Module]): Models to train.
        dataset (torch.utils.data.Dataset): Dataset.
        output_dir (str): Output directory.
        load_dir (str): Load directory.
        step (int): Step to load.
        batch_size (int): Batch size.
        batch_size_per_gpu (int): Batch size per GPU. If specified, batch_size will be ignored.
        batch_split (int): Split batch with gradient accumulation.
        max_steps (int): Max steps.
        optimizer (dict): Optimizer config.
        lr_scheduler (dict): Learning rate scheduler config.
        elastic (dict): Elastic memory management config.
        grad_clip (float or dict): Gradient clip config.
        ema_rate (float or list): Exponential moving average rates.
        fp16_mode (str): FP16 mode.
            - None: No FP16.
            - 'inflat_all': Hold a inflated fp32 master param for all params.
            - 'amp': Automatic mixed precision.
        fp16_scale_growth (float): Scale growth for FP16 gradient backpropagation.
        finetune_ckpt (dict): Finetune checkpoint.
        log_param_stats (bool): Log parameter stats.
        i_print (int): Print interval.
        i_log (int): Log interval.
        i_sample (int): Sample interval.
        i_save (int): Save interval.
        i_ddpcheck (int): DDP check interval.

        t_schedule (dict): Time schedule for flow matching.
        sigma_min (float): Minimum noise level.
    """

    def __init__(
        self,
        *args,
        snapshot_num_samples: int = 64,
        snapshot_dataset_num_samples: int = 100,
        snapshot_steps: int = 12,
        **kwargs,
    ):
        self.snapshot_num_samples = snapshot_num_samples
        self.snapshot_dataset_num_samples = snapshot_dataset_num_samples
        self.snapshot_steps = snapshot_steps
        super().__init__(*args, **kwargs)
    
    def prepare_dataloader(self, **kwargs):
        """
        Prepare dataloader.
        """
        self.data_sampler = BalancedResumableSampler(
            self.dataset,
            shuffle=True,
            batch_size=self.batch_size_per_gpu,
        )
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=max(8, int(np.ceil(os.cpu_count() / torch.cuda.device_count()))),
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            collate_fn=functools.partial(self.dataset.collate_fn, split_size=self.batch_split),
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)

    def training_losses(
        self,
        x_0: sp.SparseTensor,
        cond=None,
        num_faces=None,
        **kwargs
    ) -> Tuple[Dict, Dict]:
        """
        Compute training losses for a single timestep.

        Args:
            x_0: The [N x ... x C] sparse tensor of the inputs.
            cond: The [N x ...] tensor of additional conditions.
            num_faces: The [N] tensor of target face counts, or None if the model was
                trained without a face count condition. Dropped to the null sentinel
                on some instances so classifier-free guidance can act on it.
            kwargs: Additional arguments to pass to the backbone.

        Returns:
            a dict with the key "loss" containing a tensor of shape [N].
            may also contain other keys for different terms.
        """
        noise = x_0.replace(torch.randn_like(x_0.feats))
        t = self.sample_t(x_0.shape[0]).to(x_0.device).float()
        x_t = self.diffuse(x_0, t, noise=noise)
        mask = self.sample_mask(x_0.shape[0])
        cond = self.get_cond(cond, mask=mask, **kwargs)
        num_faces = self.drop_face_count(num_faces, mask)
        
        pred = self.training_models['denoiser'](x_t, t * 1000, cond, num_faces=num_faces, **kwargs)
        assert pred.shape == noise.shape == x_0.shape
        target = self.get_v(x_0, noise, t)
        terms = edict()
        terms["mse"] = F.mse_loss(pred.feats, target.feats)
        terms["loss"] = terms["mse"]

        # log loss with time bins
        mse_per_instance = np.array([
            F.mse_loss(pred.feats[x_0.layout[i]], target.feats[x_0.layout[i]]).item()
            for i in range(x_0.shape[0])
        ])
        time_bin = np.digitize(t.cpu().numpy(), np.linspace(0, 1, 11)) - 1
        for i in range(10):
            if (time_bin == i).sum() != 0:
                terms[f"bin_{i}"] = {"mse": mse_per_instance[time_bin == i].mean()}

        return terms, {}

    def _prepare_snapshot_batch(self, data: dict) -> dict:
        """Hook for trainers whose dataloader does not yield ``x_0`` directly.

        The snapshot paths index ``data['x_0']`` and slice every value in the
        batch dict, so a trainer that builds ``x_0`` inside the training step
        (e.g. by running a frozen encoder) has to materialize it here first.
        """
        return data

    def _extract_sparse_sample(self, sample):
        return sample['x_0'] if isinstance(sample, dict) else sample

    def _gather_sparse_sample(self, value: sp.SparseTensor, num_samples: int):
        if self.world_size == 1:
            return value[:num_samples]

        feats = value.feats.detach().cpu()
        coords = value.coords.detach().cpu()
        feats_list = [None] * self.world_size if self.is_master else None
        coords_list = [None] * self.world_size if self.is_master else None
        dist.gather_object(feats, feats_list, dst=0)
        dist.gather_object(coords, coords_list, dst=0)

        if self.is_master:
            gathered = [
                sp.SparseTensor(feats=f, coords=c)
                for f, c in zip(feats_list, coords_list)
            ]
            return sp.sparse_cat(gathered)[:num_samples]
        return None

    def _gather_image_sample(self, value: torch.Tensor, num_samples: int):
        value = value.contiguous()
        if self.world_size == 1:
            return value[:num_samples]

        if self.is_master:
            gathered = [torch.empty_like(value) for _ in range(self.world_size)]
        else:
            gathered = []
        dist.gather(value, gathered, dst=0)

        if self.is_master:
            return torch.cat(gathered, dim=0)[:num_samples]
        return None

    def _export_latent_meshes(self, value: sp.SparseTensor, mesh_dir: str):
        os.makedirs(mesh_dir, exist_ok=True)
        meshes = self.dataset.decode_latent(value.cuda())
        for i, mesh in enumerate(meshes):
            mesh.export(os.path.join(mesh_dir, f'{i:04d}.obj'))

    def _export_condition_images(self, value: torch.Tensor, image_dir: str, offset: int = 0):
        os.makedirs(image_dir, exist_ok=True)
        value_range = getattr(self.dataset, 'value_range', (0, 1))
        for i in range(value.shape[0]):
            tv_save_image(
                value[i],
                os.path.join(image_dir, f'{offset + i:04d}.png'),
                normalize=True,
                value_range=value_range,
            )

    @torch.no_grad()
    def snapshot_dataset(self, num_samples=None, batch_size=4):
        if not self.is_master:
            return

        num_samples = self.snapshot_dataset_num_samples if num_samples is None else num_samples
        print(f'\nSampling {num_samples} dataset meshes...', end='')
        dataloader = DataLoader(
            copy.deepcopy(self.dataset),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )
        data_iterator = cycle(dataloader)
        mesh_dir = os.path.join(self.output_dir, 'samples', 'dataset', 'meshes', 'sample_gt')
        cond_dir = os.path.join(self.output_dir, 'samples', 'dataset', 'meshes', 'condition')
        os.makedirs(mesh_dir, exist_ok=True)
        os.makedirs(cond_dir, exist_ok=True)

        offset = 0
        while offset < num_samples:
            data = next(data_iterator)
            data = self._prepare_snapshot_batch(data)
            batch = min(data['x_0'].shape[0], num_samples - offset)
            value = data['x_0'][:batch]
            cond = data['cond'][:batch]
            meshes = self.dataset.decode_latent(value.cuda())
            for mesh in meshes:
                mesh.export(os.path.join(mesh_dir, f'{offset:04d}.obj'))
                offset += 1
            self._export_condition_images(cond, cond_dir, offset - len(meshes))

        print(' Done.')

    @torch.no_grad()
    def snapshot(self, suffix=None, num_samples=None, batch_size=4, verbose=False):
        num_samples = self.snapshot_num_samples if num_samples is None else num_samples
        if self.is_master:
            print(f'\nSampling {num_samples} meshes...', end='')

        if suffix is None:
            suffix = f'step{self.step:07d}'

        num_samples_per_process = int(math.ceil(num_samples / self.world_size))
        amp_context = functools.partial(torch.autocast, device_type='cuda', dtype=self.mix_precision_dtype) \
            if self.mix_precision_mode == 'amp' else nullcontext
        with amp_context():
            local = self.run_snapshot(num_samples_per_process, batch_size=batch_size, verbose=verbose)

        for key in ['sample_gt', 'sample']:
            if key not in local:
                continue
            value = self._extract_sparse_sample(local[key]['value'])
            value = self._gather_sparse_sample(value, num_samples)
            if self.is_master:
                mesh_dir = os.path.join(self.output_dir, 'samples', suffix, 'meshes', key)
                self._export_latent_meshes(value, mesh_dir)

        if 'image' in local and local['image']['type'] == 'image':
            value = self._gather_image_sample(local['image']['value'], num_samples)
            if self.is_master:
                cond_dir = os.path.join(self.output_dir, 'samples', suffix, 'meshes', 'condition')
                self._export_condition_images(value, cond_dir)

        if self.is_master:
            print(' Done.')
    
    @torch.no_grad()
    def run_snapshot(
        self,
        num_samples: int,
        batch_size: int,
        verbose: bool = False,
    ) -> Dict:
        dataloader = DataLoader(
            copy.deepcopy(self.dataset),
            batch_size=num_samples,
            shuffle=True,
            num_workers=0,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )
        data = next(iter(dataloader))
        data = self._prepare_snapshot_batch(data)

        # inference
        sampler = self.get_sampler()
        sample = []
        cond_vis = []
        for i in range(0, num_samples, batch_size):
            batch_data = {k: v[i:i+batch_size] for k, v in data.items()}
            batch_data = recursive_to_device(batch_data, 'cuda')
            noise = batch_data['x_0'].replace(torch.randn_like(batch_data['x_0'].feats))
            cond_vis.append(self.vis_cond(**batch_data))
            del batch_data['x_0']
            args = self.get_inference_cond(**batch_data)
            res = sampler.sample(
                self.models['denoiser'],
                noise=noise,
                **args,
                steps=self.snapshot_steps, guidance_strength=3.0, verbose=verbose,
            )
            sample.append(res.samples)
        sample = sp.sparse_cat(sample)
        
        sample_gt = {k: v for k, v in data.items()}
        sample = {k: v if k != 'x_0' else sample for k, v in data.items()}
        sample_dict = {
            'sample_gt': {'value': sample_gt, 'type': 'sample'},
            'sample': {'value': sample, 'type': 'sample'},
        }
        sample_dict.update(dict_reduce(cond_vis, None, {
            'value': lambda x: torch.cat(x, dim=0),
            'type': lambda x: x[0],
        }))
        
        return sample_dict


class SparseFlowMatchingCFGTrainer(ClassifierFreeGuidanceMixin, SparseFlowMatchingTrainer):
    """
    Trainer for sparse diffusion model with flow matching objective and classifier-free guidance.
    
    Args:
        models (dict[str, nn.Module]): Models to train.
        dataset (torch.utils.data.Dataset): Dataset.
        output_dir (str): Output directory.
        load_dir (str): Load directory.
        step (int): Step to load.
        batch_size (int): Batch size.
        batch_size_per_gpu (int): Batch size per GPU. If specified, batch_size will be ignored.
        batch_split (int): Split batch with gradient accumulation.
        max_steps (int): Max steps.
        optimizer (dict): Optimizer config.
        lr_scheduler (dict): Learning rate scheduler config.
        elastic (dict): Elastic memory management config.
        grad_clip (float or dict): Gradient clip config.
        ema_rate (float or list): Exponential moving average rates.
        fp16_mode (str): FP16 mode.
            - None: No FP16.
            - 'inflat_all': Hold a inflated fp32 master param for all params.
            - 'amp': Automatic mixed precision.
        fp16_scale_growth (float): Scale growth for FP16 gradient backpropagation.
        finetune_ckpt (dict): Finetune checkpoint.
        log_param_stats (bool): Log parameter stats.
        i_print (int): Print interval.
        i_log (int): Log interval.
        i_sample (int): Sample interval.
        i_save (int): Save interval.
        i_ddpcheck (int): DDP check interval.

        t_schedule (dict): Time schedule for flow matching.
        sigma_min (float): Minimum noise level.
        p_uncond (float): Probability of dropping conditions.
    """
    pass


class ImageConditionedSparseFlowMatchingCFGTrainer(ImageConditionedMixin, SparseFlowMatchingCFGTrainer):
    """
    Trainer for sparse image-conditioned diffusion model with flow matching objective and classifier-free guidance.
    
    Args:
        models (dict[str, nn.Module]): Models to train.
        dataset (torch.utils.data.Dataset): Dataset.
        output_dir (str): Output directory.
        load_dir (str): Load directory.
        step (int): Step to load.
        batch_size (int): Batch size.
        batch_size_per_gpu (int): Batch size per GPU. If specified, batch_size will be ignored.
        batch_split (int): Split batch with gradient accumulation.
        max_steps (int): Max steps.
        optimizer (dict): Optimizer config.
        lr_scheduler (dict): Learning rate scheduler config.
        elastic (dict): Elastic memory management config.
        grad_clip (float or dict): Gradient clip config.
        ema_rate (float or list): Exponential moving average rates.
        fp16_mode (str): FP16 mode.
            - None: No FP16.
            - 'inflat_all': Hold a inflated fp32 master param for all params.
            - 'amp': Automatic mixed precision.
        fp16_scale_growth (float): Scale growth for FP16 gradient backpropagation.
        finetune_ckpt (dict): Finetune checkpoint.
        log_param_stats (bool): Log parameter stats.
        i_print (int): Print interval.
        i_log (int): Log interval.
        i_sample (int): Sample interval.
        i_save (int): Save interval.
        i_ddpcheck (int): DDP check interval.

        t_schedule (dict): Time schedule for flow matching.
        sigma_min (float): Minimum noise level.
        p_uncond (float): Probability of dropping conditions.
        image_cond_model (str): Image conditioning model.
    """
    pass


class PointConditionedSparseFlowMatchingCFGTrainer(PointConditionedMixin, SparseFlowMatchingCFGTrainer):
    """Point-cloud-conditioned sparse flow-matching trainer with CFG."""
    pass


class MultiImageConditionedSparseFlowMatchingCFGTrainer(MultiImageConditionedMixin, SparseFlowMatchingCFGTrainer):
    """
    Trainer for sparse image-conditioned diffusion model with flow matching objective and classifier-free guidance.
    
    Args:
        models (dict[str, nn.Module]): Models to train.
        dataset (torch.utils.data.Dataset): Dataset.
        output_dir (str): Output directory.
        load_dir (str): Load directory.
        step (int): Step to load.
        batch_size (int): Batch size.
        batch_size_per_gpu (int): Batch size per GPU. If specified, batch_size will be ignored.
        batch_split (int): Split batch with gradient accumulation.
        max_steps (int): Max steps.
        optimizer (dict): Optimizer config.
        lr_scheduler (dict): Learning rate scheduler config.
        elastic (dict): Elastic memory management config.
        grad_clip (float or dict): Gradient clip config.
        ema_rate (float or list): Exponential moving average rates.
        fp16_mode (str): FP16 mode.
            - None: No FP16.
            - 'inflat_all': Hold a inflated fp32 master param for all params.
            - 'amp': Automatic mixed precision.
        fp16_scale_growth (float): Scale growth for FP16 gradient backpropagation.
        finetune_ckpt (dict): Finetune checkpoint.
        log_param_stats (bool): Log parameter stats.
        i_print (int): Print interval.
        i_log (int): Log interval.
        i_sample (int): Sample interval.
        i_save (int): Save interval.
        i_ddpcheck (int): DDP check interval.

        t_schedule (dict): Time schedule for flow matching.
        sigma_min (float): Minimum noise level.
        p_uncond (float): Probability of dropping conditions.
        image_cond_model (str): Image conditioning model.
    """
    pass
