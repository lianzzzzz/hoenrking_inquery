"""HonorSkinQA V7 public web entry. Deploy this file on Streamlit Cloud."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import zipfile
import streamlit as st

os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')

@st.cache_resource(show_spinner=False)
def prepare_source(digest):
    target=Path(tempfile.mkdtemp(prefix='honorskinqa-'))
    with zipfile.ZipFile(Path(__file__).resolve().with_name('honorskinqa_data.zip')) as z:
        z.extractall(target)
    return str(target)

bundle=Path(__file__).resolve().with_name('honorskinqa_data.zip')
root=prepare_source(hashlib.sha256(bundle.read_bytes()).hexdigest())
if root not in sys.path:
    sys.path.insert(0,root)
from app_v7 import main
main()
