"""Rewrite model files with float16 weights (zerzabar.group_model.half). The float32
original is kept as <group>/crap/<name>.fp32.pt. Files already float16 are skipped.

    python scripts/half_weights.py tmp/checkpoints/latin/v001_latin_k.pt ...
"""
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from zerzabar.group_model import half   # noqa: E402

for path in sys.argv[1:]:
    b = torch.load(path, map_location='cpu', weights_only=False)
    if all(v.dtype != torch.float32 for v in b['state_dict'].values()):
        print('already float16:', path)
        continue
    keep = os.path.join(os.path.dirname(path), 'crap',
                        os.path.basename(path)[:-3] + '.fp32.pt')
    os.makedirs(os.path.dirname(keep), exist_ok=True)
    shutil.copy2(path, keep)
    b['state_dict'] = half(b['state_dict'])
    tmp = path + '.tmp'
    torch.save(b, tmp)
    os.replace(tmp, path)
    print(f'{path}: {os.path.getsize(keep) / 2**20:.0f} -> {os.path.getsize(path) / 2**20:.0f} MB')
