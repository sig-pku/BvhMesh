from octbvh.datasets.bvh import get_bvh_dataset
from octbvh.datasets.octedge import get_octedge_dataset
from octbvh.datasets.octedge_bvh import get_octedge_bvh_dataset

def build_dataset(flags):
  if flags.name == 'bvh':
    return get_bvh_dataset(flags)
  elif flags.name == 'octedge':
    return get_octedge_dataset(flags)
  elif flags.name == 'octedge_bvh':
    return get_octedge_bvh_dataset(flags)
  else:
    raise ValueError(f'Unsupported dataset: {flags.name}')
