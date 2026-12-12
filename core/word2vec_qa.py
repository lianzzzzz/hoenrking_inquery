"""Static Chinese word-vector retrieval baseline for HonorSkinQA."""
import json
from pathlib import Path
from urllib.request import Request, urlopen
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
VECTOR_PATH = DATA / '45000-small.txt'
VECTOR_URL = 'https://raw.githubusercontent.com/cliuxinxin/TX-WORD2VEC-SMALL/master/45000-small.txt'


def download_vectors(path=VECTOR_PATH):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.part')
    print('正在下载中文预训练词向量（约82 MB）...', flush=True)
    try:
        request = Request(VECTOR_URL, headers={'User-Agent': 'Mozilla/5.0'})
        with urlopen(request, timeout=90) as response, temp.open('wb') as f:
            total = 0
            next_report = 10 * 1024 * 1024
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
                if total >= next_report:
                    print(f'已下载 {total / 1024**2:.0f} MB', flush=True)
                    next_report += 10 * 1024 * 1024
        if total < 1024 * 1024:
            raise ValueError('下载文件过小，请检查网络或链接')
        temp.replace(path)
    except Exception:
        temp.unlink(missing_ok=True)
        print('自动下载失败。可手动下载下面的文件并保存至 data/45000-small.txt：')
        print(VECTOR_URL)
        raise


def load_vectors(path):
    vectors = {}
    dim = None
    with path.open(encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            parts = line.strip().split()
            if not parts:
                continue
            if line_no == 1 and len(parts) == 2 and all(p.isdigit() for p in parts):
                dim = int(parts[1])
                continue
            if dim is None:
                dim = len(parts) - 1
            if len(parts) != dim + 1 or dim < 2:
                continue
            try:
                vector = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                continue
            if np.isfinite(vector).all():
                vectors[parts[0]] = vector
    if not vectors:
        raise ValueError('词向量文件没有有效记录，请检查文件格式')
    return vectors, dim


def unit(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


class WordVectorQA:
    def __init__(self, qa, path=VECTOR_PATH):
        import jieba
        self.tokenizer = jieba.Tokenizer()
        self.tokenizer.initialize()
        for item in qa:
            if item.get('entity'):
                self.tokenizer.add_word(item['entity'], freq=100000)
        download_vectors(path)
        print('正在读取预训练词向量...', flush=True)
        self.vectors, self.dim = load_vectors(path)
        print(f'有效词向量数量：{len(self.vectors)}；维度：{self.dim}')
        self.qa = qa
        print('正在计算知识库的平均词向量...', flush=True)
        self.matrix = np.stack([self.encode(x['question'])[0] for x in qa])

    def encode(self, text):
        tokens = [w for w in self.tokenizer.lcut(text) if any(c.isalnum() for c in w)]
        used = [w for w in tokens if w in self.vectors]
        # OOV words are skipped; never fabricate their embeddings.
        if not used:
            return np.zeros(self.dim, dtype=np.float32), tokens, used
        v = np.mean([self.vectors[w] for w in used], axis=0)
        return unit(v), tokens, used

    def score(self, query):
        vector, tokens, used = self.encode(query)
        if not used or not np.any(vector):
            return None, tokens, used
        scores = self.matrix @ vector
        scores[np.linalg.norm(self.matrix, axis=1) == 0] = -np.inf
        return scores, tokens, used



if __name__ == "__main__":
    download_vectors()
    vectors, dim = load_vectors(VECTOR_PATH)
    print(f"Loaded {len(vectors)} vectors, {dim} dimensions.")
