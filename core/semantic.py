"""BERT model loading and normalized semantic index construction."""
from core.knowledge import DATA, ROOT, MODEL, INTENTS, load_knowledge, make_qa
from core.runtime_paths import local_model, static_vectors
import os

def build_index():
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(2)
    rows,ds,reviews,articles=load_knowledge(); qa=make_qa(rows)
    local=local_model()
    try:
        model=SentenceTransformer(str(local) if local else MODEL,device='cpu',local_files_only=False)
    except Exception as e:
        raise RuntimeError('服务器无法加载BERT模型，请检查托管日志与模型下载网络。') from e
    mat=model.encode([x['question'] for x in qa],normalize_embeddings=True,show_progress_bar=False,batch_size=16)
    intents=[(k,s) for k,vs in INTENTS.items() for s in vs]
    imat=model.encode([s for k,s in intents],normalize_embeddings=True,show_progress_bar=False,batch_size=16)
    word=None
    vectors=static_vectors()
    if vectors is None and os.environ.get('HONOR_STATIC_VECTORS','1') == '1':
        try:
            from core.word2vec_qa import download_vectors, VECTOR_PATH
            download_vectors()
            vectors=VECTOR_PATH
        except Exception as e:
            print('静态词向量下载失败，继续使用BERT：', e, flush=True)
    if os.environ.get('HONOR_STATIC_VECTORS','1') == '0':
        vectors=None
    if vectors is not None:
        try:
            from core.word2vec_qa import WordVectorQA
            word=WordVectorQA(qa,path=vectors)
        except Exception as e: print('静态词向量辅助不可用：',e)
    descriptions=['；'.join(str(r.get(f) or '') for f in ('skin','description','tag','series','collab','quality')) for r in rows]
    dmat=model.encode(descriptions,normalize_embeddings=True,show_progress_bar=False,batch_size=16)
    amat=model.encode([a['title']+' '+a['category'] for a in articles],normalize_embeddings=True,show_progress_bar=False,batch_size=16) if articles else None
    return rows,ds,reviews,articles,qa,model,mat,intents,imat,word,dmat,amat
