"""Verify and stage the pinned assets used to rebuild expression embeddings."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import zipfile

from rebuild_from_source import EMBEDDING_ASSETS, ROOT, sha256

CACHE = ROOT / 'tmp/10_embedding_models'
REPOSITORY = 'https://huggingface.co/ctheodoris/Geneformer/resolve'
REVISION_12L = '5197a60707457a72cf3c6f663e3eae65fc276831'
REVISION_V1 = '1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5'
CELLWHISPERER_URL = (
    'https://medical-epigenomics.org/papers/schaefer2025cellwhisperer/'
    'data/models/cellwhisperer_clip_v1.ckpt'
)
CELLWHISPERER_CHECKPOINT = {
    'bytes': 1463915796,
    'sha256': 'f152d591d6f9cbd8b7f7a8f73e2e5874585124568be297f142284911a8c539a6',
}
PROJECTION = 'cellwhisperer_projection.pt'
HGNC = 'hgnc_complete_set.txt'
PROJECTION_TENSORS = (
    ('feature_nonlinear.0.weight', (2048, 512)),
    ('feature_nonlinear.1.weight', (2048,)),
    ('feature_nonlinear.1.bias', (2048,)),
    ('feature_nonlinear.1.running_mean', (2048,)),
    ('feature_nonlinear.1.running_var', (2048,)),
    ('feature_nonlinear.1.num_batches_tracked', ()),
    ('feature_nonlinear.3.weight', (2048, 2048)),
    ('feature_nonlinear.3.bias', (2048,)),
    ('feature_shortcut.weight', (2048, 512)),
    ('feature_shortcut.bias', (2048,)),
    ('feature_block_ln.weight', (2048,)),
    ('feature_block_ln.bias', (2048,)),
)


def check(path, expected):
    if path.stat().st_size != expected['bytes'] or sha256(path) != expected['sha256']:
        raise ValueError(f'File does not match the pinned manifest: {path}')


def download(url, destination, expected):
    print(f'Downloading {destination.name}', flush=True)
    with urlopen(url, timeout=60) as response, destination.open('wb') as stream:
        remaining = expected['bytes']
        while chunk := response.read(min(1024 * 1024, remaining + 1)):
            if len(chunk) > remaining:
                raise ValueError(f'Download exceeds the pinned size: {url}')
            stream.write(chunk)
            remaining -= len(chunk)
    check(destination, expected)


def extract_projection(checkpoint, destination):
    import torch

    check(checkpoint, CELLWHISPERER_CHECKPOINT)
    # These storage records belong to the exact checkpoint verified above.
    # Read only tensor bytes, leaving the upstream pickle untouched.
    with zipfile.ZipFile(checkpoint) as archive:
        tensors = {}
        for index, (name, shape) in enumerate(PROJECTION_TENSORS, 200):
            dtype = torch.int64 if not shape else torch.float32
            storage = bytearray(archive.read(f'archive/data/{index}'))
            tensors[name] = torch.frombuffer(storage, dtype=dtype).reshape(shape).clone()
    torch.save(tensors, destination)


def geneformer_url(name):
    revision = REVISION_12L if name.startswith('geneformer-12L-30M/') else REVISION_V1
    return f'{REPOSITORY}/{revision}/{name}'


def stage(name, expected, args):
    target = args.output / name
    if target.exists():
        check(target, expected)
        print(f'Verified {name}')
        return
    cached = args.source / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        temporary = Path(staging) / target.name
        if name == HGNC and args.hgnc is not None:
            shutil.copyfile(args.hgnc, temporary)
        elif name == PROJECTION and args.cellwhisperer_checkpoint is not None:
            extract_projection(args.cellwhisperer_checkpoint, temporary)
        elif cached.is_file():
            shutil.copyfile(cached, temporary)
        elif args.download and name == PROJECTION:
            checkpoint = args.source / 'cellwhisperer_clip_v1.ckpt'
            if not checkpoint.is_file():
                checkpoint = Path(staging) / checkpoint.name
                download(CELLWHISPERER_URL, checkpoint, CELLWHISPERER_CHECKPOINT)
            extract_projection(checkpoint, temporary)
        elif args.download and name != HGNC:
            download(geneformer_url(name), temporary, expected)
        else:
            raise FileNotFoundError(f'Missing {name}. Provide the pinned asset via --source'
                                    ' or see --help for download and local input options.')
        check(temporary, expected)
        # In a concurrent run the same verified content may already be present.
        temporary.replace(target)
    print(f'Staged and verified {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=CACHE, help='Destination asset directory.')
    parser.add_argument('--source', type=Path, default=CACHE, help='Existing asset cache to copy from.')
    parser.add_argument('--download', action='store_true', help='Fetch missing Geneformer and CellWhisperer files.')
    parser.add_argument('--hgnc', type=Path, help='Path to the exact HGNC snapshot listed in the manifest.')
    parser.add_argument('--cellwhisperer-checkpoint', type=Path, help='Extract a missing projection from this official local checkpoint.')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'rebuild_source_manifest.json').read_text(encoding='utf-8'))
    try:
        for name in EMBEDDING_ASSETS:
            stage(name, manifest[f'tmp/10_embedding_models/{name}'], args)
    except (OSError, ValueError) as error:
        parser.exit(1, f'Asset setup failed: {error}\n')
    print(f'All {len(EMBEDDING_ASSETS)} assets verified in {args.output.resolve()}')


if __name__ == '__main__':
    main()
