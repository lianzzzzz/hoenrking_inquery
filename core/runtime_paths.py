"""Reuse existing model and static vectors without copying or downloading."""
import os
import sys
from pathlib import Path
from core.knowledge import ROOT


def project_roots():
    yield ROOT
    exe = Path(sys.executable)
    # Windows venv: project/.venv/Scripts/python.exe
    if exe.parent.name.lower() == 'scripts':
        yield exe.parent.parent.parent
    old = os.environ.get('HONORSKINQA_ORIGINAL', r'D:\HonorSkinQA_stage1\HonorSkinQA_stage1')
    if old:
        yield Path(old)


def local_model():
    for root in project_roots():
        path = root / 'models' / 'bge-small-zh-v1.5'
        if (path / 'config.json').is_file():
            return path
    return None


def static_vectors():
    for root in project_roots():
        path = root / 'data' / '45000-small.txt'
        if path.is_file():
            return path
    return None
