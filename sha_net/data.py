"""Offline natural-language corpus from installed CPython docstrings.
No dataset redistribution; files assigned to disjoint splits by path hash.
See https://docs.python.org/3/license.html for CPython licensing.
"""
import ast
import hashlib
import sysconfig
from pathlib import Path
import torch


def corpus(path=None):
    if path is not None:
        raw = Path(path).read_bytes()
        if len(raw)<10000:
            raise ValueError('Corpus too small')
        n=len(raw); cuts=(int(n*.8),int(n*.9))
        splits={'train':raw[:cuts[0]],'val':raw[cuts[0]:cuts[1]],'test':raw[cuts[1]:]}
        source=str(path); counts=None
    else:
        root=Path(sysconfig.get_path('stdlib'))
        buckets={k:[] for k in ('train','val','test')}; counts={k:0 for k in buckets}
        for p in sorted(root.rglob('*.py')):
            rel=p.relative_to(root)
            if any(x in ('site-packages','dist-packages','test','tests','__pycache__') for x in rel.parts):
                continue
            try:
                tree=ast.parse(p.read_text(encoding='utf-8'))
            except (UnicodeError,OSError,SyntaxError):
                continue
            docs=[ast.get_docstring(n) for n in ast.walk(tree) if isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))]
            s='\n\n'.join(d for d in docs if d)
            if not s: continue
            h=int.from_bytes(hashlib.sha256(str(rel).encode()).digest()[:4],'big')%10
            key='train' if h<8 else ('val' if h==8 else 'test')
            buckets[key].append(s); counts[key]+=1
        splits={k:'\n\n'.join(v).encode('utf-8') for k,v in buckets.items()}; source='installed CPython stdlib docstrings (path-hash split)'
    meta={'source':source,'files':counts,'bytes':{k:len(v) for k,v in splits.items()},'sha256':{k:hashlib.sha256(v).hexdigest() for k,v in splits.items()}}
    return {k:torch.tensor(list(v),dtype=torch.long) for k,v in splits.items()},meta
