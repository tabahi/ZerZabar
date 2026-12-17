"""Pack and unpack the training data: data/ and sources/.

    python scripts/training_data.py unpack             # training_data.tar.xz.* -> data/ sources/
    python scripts/training_data.py unpack --force     # ... replacing files that are already there
    python scripts/training_data.py pack               # after changing the data: rebuild the archive

These folders are over 600 MB and are only needed for training, so git carries them as one archive and ignores the
folders themselves (.gitignore). They are very alike (data/ is a split of sources/base_dicts/, much of which is in sources/ too),
so one solid xz stream with a large window, files of the same name next to each other, is a small fraction of that.
The few files that code, tests or docs read directly stay in git as they are (KEEP). The archive is written in parts
(.000, .001, ...) because GitHub warns about files over 50 MB and refuses them over 100 MB.
"""
import argparse
import glob
import io
import lzma
import os
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHIVE = os.path.join(ROOT, 'training_data.tar.xz')
PART_SIZE = 45_000_000
FOLDERS = ('data', 'sources')
KEEP = {'sources/' + f for f in
        ('DICT_LICENSES.tsv', 'PROVENANCE.tsv', 'own_readings.tsv', 'REMOVED.md', 'readme.md')}


def parts():
    return sorted(glob.glob(ARCHIVE + '.[0-9][0-9][0-9]'))


def files():
    out = []
    for folder in FOLDERS:
        for d, dirs, names in os.walk(os.path.join(ROOT, folder)):
            dirs[:] = [x for x in dirs if x != '__pycache__' and not x.startswith('.')]
            for n in names:
                rel = os.path.relpath(os.path.join(d, n), ROOT).replace(os.sep, '/')
                if rel not in KEEP and not n.startswith('.'):
                    out.append(rel)
    return sorted(out, key=lambda p: (p.rsplit('/', 1)[-1], p))


def pack():
    names = files()
    if not names:
        sys.exit('nothing to pack: data/ and sources/ are empty (unpack first)')
    filters = [{'id': lzma.FILTER_LZMA2, 'preset': 9, 'dict_size': 256 << 20}]
    with lzma.open(ARCHIVE + '.tmp', 'wb', filters=filters) as z:
        with tarfile.open(fileobj=z, mode='w|') as tar:
            for rel in names:
                info = tar.gettarinfo(os.path.join(ROOT, rel), arcname=rel)
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                with open(os.path.join(ROOT, rel), 'rb') as f:
                    tar.addfile(info, f)
    size = os.path.getsize(ARCHIVE + '.tmp')
    for old in parts():
        os.remove(old)
    with open(ARCHIVE + '.tmp', 'rb') as f:
        for i, chunk in enumerate(iter(lambda: f.read(PART_SIZE), b'')):
            with open(f'{ARCHIVE}.{i:03d}', 'wb') as out:
                out.write(chunk)
    os.remove(ARCHIVE + '.tmp')
    print(f'{len(names)} files -> {len(parts())} parts, {size / 1e6:.0f} MB')


def unpack(force):
    written = kept = 0
    if not parts():
        sys.exit(f'{ARCHIVE}.000: not found')
    data = io.BytesIO()
    for p in parts():
        with open(p, 'rb') as f:
            data.write(f.read())
    data.seek(0)
    with tarfile.open(fileobj=data, mode='r|xz') as tar:
        for info in tar:
            path = info.name.split('/')
            if not info.isfile() or path[0] not in FOLDERS or '..' in path:
                sys.exit(f'unexpected entry in the archive: {info.name}')
            dst = os.path.join(ROOT, *path)
            if os.path.exists(dst) and not force:
                kept += 1
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with tar.extractfile(info) as src, open(dst, 'wb') as out:
                while chunk := src.read(1 << 20):
                    out.write(chunk)
            written += 1
    print(f'{written} files unpacked' + (f', {kept} already there (--force replaces them)' if kept else ''))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('command', choices=['pack', 'unpack'])
    ap.add_argument('--force', action='store_true', help='unpack: replace files that already exist')
    a = ap.parse_args()
    pack() if a.command == 'pack' else unpack(a.force)
