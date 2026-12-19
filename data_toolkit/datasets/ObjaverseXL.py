import os
import argparse
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import pandas as pd
import objaverse.xl as oxl
from objaverse.xl.sketchfab import SketchfabDownloader
from utils import get_file_hash
import tempfile
import time
import urllib.request
import zipfile


SKETCHFAB_CURATED_CSV = "hf://datasets/JeffreyXiang/TRELLIS-500K/ObjaverseXL_sketchfab.csv"

HF_CANONICAL_ENDPOINT = "https://huggingface.co"

DOWNLOAD_ATTEMPTS = 5


class _FetchedResponse:
    """Minimal urlopen stand-in: objaverse only uses the response as a context manager
    and calls .read() once."""

    def __init__(self, content: bytes):
        self._content = content

    def read(self, *args, **kwargs) -> bytes:
        return self._content

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def _patch_urlopen_for_hf_downloads():
    """Make objaverse's urllib downloads mirror-aware and retrying.

    Two problems are fixed here. objaverse hardcodes https://huggingface.co, so it ignores
    HF_ENDPOINT and fails outright where only a mirror is reachable. It also collects the
    download pool with imap_unordered, so a single transient network error (e.g.
    IncompleteRead) propagates and kills the whole run; retrying inside the worker keeps
    the pool alive. The body is read here because that is where truncation surfaces.
    Workers are forked, so patching here also covers the download pool.
    """
    endpoint = os.environ.get('HF_ENDPOINT', '').rstrip('/')
    original_urlopen = urllib.request.urlopen

    def urlopen(url, *args, **kwargs):
        if isinstance(url, str) and url.startswith(HF_CANONICAL_ENDPOINT) and endpoint:
            url = endpoint + url[len(HF_CANONICAL_ENDPOINT):]
        for attempt in range(DOWNLOAD_ATTEMPTS):
            try:
                with original_urlopen(url, *args, **kwargs) as response:
                    return _FetchedResponse(response.read())
            except Exception:
                if attempt == DOWNLOAD_ATTEMPTS - 1:
                    raise
                time.sleep(2 ** attempt)

    urllib.request.urlopen = urlopen


def add_args(parser: argparse.ArgumentParser):
    parser.add_argument('--source', type=str, default='sketchfab',
                        help='Data source to download annotations from '
                             '(github, sketchfab, sketchfab_full)')


def get_metadata(source, **kwargs):
    if source == 'sketchfab':
        metadata = pd.read_csv(SKETCHFAB_CURATED_CSV)
    elif source == 'github':
        metadata = pd.read_csv("hf://datasets/JeffreyXiang/TRELLIS-500K/ObjaverseXL_github.csv")
    elif source == 'sketchfab_full':
        # Every Sketchfab asset, not just the curated TRELLIS-500K subset. Read the source
        # parquet directly instead of oxl.get_annotations(), which also loads github,
        # thingiverse and smithsonian. Assets outside the curated subset have no aesthetic
        # score; real scores start at 5.5, so 5.0 passes the >= 4.5 / 5.0 dataset filters
        # while staying identifiable.
        annotations = SketchfabDownloader.get_annotations()
        metadata = annotations[['sha256', 'fileIdentifier']].rename(
            columns={'fileIdentifier': 'file_identifier'}).set_index('sha256')
        curated = pd.read_csv(SKETCHFAB_CURATED_CSV).set_index('sha256')
        metadata = metadata.combine_first(curated)
        metadata['aesthetic_score'] = metadata['aesthetic_score'].fillna(5.0)
        metadata = metadata[curated.columns].reset_index()
    else:
        raise ValueError(f"Invalid source: {source}")
    return metadata
        

def download(metadata, output_dir, **kwargs):    
    os.makedirs(os.path.join(output_dir, 'raw'), exist_ok=True)

    _patch_urlopen_for_hf_downloads()

    # download annotations
    annotations = oxl.get_annotations()
    annotations = annotations[annotations['sha256'].isin(metadata['sha256'].values)]
    
    # download and render objects
    file_paths = oxl.download_objects(
        annotations,
        download_dir=os.path.join(output_dir, "raw"),
        save_repo_format="zip",
    )
    
    downloaded = {}
    metadata = metadata.set_index("file_identifier")
    for k, v in file_paths.items():
        sha256 = metadata.loc[k, "sha256"]
        downloaded[sha256] = os.path.relpath(v, output_dir)

    return pd.DataFrame(downloaded.items(), columns=['sha256', 'local_path'])

def foreach_instance(metadata, output_dir, func, max_workers=None, desc='Processing objects', no_file=False):
    records = []
    if max_workers is None or max_workers <= 0:
        max_workers = os.cpu_count()

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor, \
            tqdm(total=len(metadata), desc=desc) as pbar:

            def worker(metadatum):
                try:
                    sha256 = metadatum['sha256']
                    if no_file:
                        record = func(None, metadatum)
                    else:
                        local_path = metadatum['local_path']
                        if local_path.startswith('raw/github/repos/'):
                            path_parts = local_path.split('/')
                            file_name = os.path.join(*path_parts[5:])
                            zip_file = os.path.join(output_dir, *path_parts[:5])
                            import tempfile, zipfile
                            with tempfile.TemporaryDirectory() as tmp_dir:
                                with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                                    # Extract only the specific file, not the entire archive
                                    zip_ref.extract(file_name, tmp_dir)
                                file = os.path.join(tmp_dir, file_name)
                                record = func(file, metadatum)
                        else:
                            file = os.path.join(output_dir, local_path)
                            record = func(file, metadatum)

                    if record is not None:
                        records.append(record)
                    pbar.update()
                    return record
                except Exception as e:
                    print(f"Error processing object {metadatum.get('sha256', 'unknown')}: {e}", flush=True)
                    pbar.update()
                    return None

            futures = []
            for metadatum in metadata.to_dict('records'):
                future = executor.submit(worker, metadatum)
                futures.append(future)

            # Wait for all futures to complete
            for future in futures:
                try:
                    future.result()
                except Exception as e:
                    print(f"Future raised exception: {e}", flush=True)
    except Exception as e:
        print(f"Error happened during processing: {e}", flush=True)

    return pd.DataFrame.from_records(records)