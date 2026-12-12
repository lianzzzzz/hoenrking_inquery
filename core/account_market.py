"""Offline account asking-price analysis. No account access or transaction operations."""
import re, json, csv, io, math, statistics, unicodedata
from datetime import date
from core.knowledge import DATA, normalize

FIELDS={'skins':'皮肤总数','vip':'贵族等级','collector':'荣耀典藏','legend':'普通传说','epic':'史诗','unmatch':'无双','heroes':'英雄数量'}
SCALES={'skins':100,'vip':3,'collector':2,'legend':15,'epic':50,'unmatch':2,'heroes':30}
WEIGHTS={'skins':2,'vip':1,'collector':2,'legend':1.4,'epic':.7,'unmatch':1.5,'heroes':.5}
SERVERS=('安卓QQ','苹果QQ','安卓微信','苹果微信')
INTENTS={
 'estimate':['我的账号能卖多少钱','这个号值多少钱','帮我给账号估价','V8三百皮肤两个典藏的号值多少'],
 'market':['账号挂牌行情和均价','拥有三百个皮肤的账号通常挂牌多少钱','账号挂牌价格范围'],
 'budget':['预算500元可以找什么配置的账号','一千元以内的号有哪些','按预算筛选账号'],
 'value':['哪些皮肤对账号价值影响大','账号价值由什么决定','典藏皮肤是否影响账号价值'],
 'compare':['两个账号哪个挂牌价格合理','对比两个账号的配置和估值','A号和B号哪个性价比高'],
 'rarity':['我拥有的限定皮肤稀有吗','分析我的皮肤收藏稀缺性','哪些皮肤属于稀有类型']}
LABELS=dict(zip(INTENTS,['账号估价','账号行情','预算匹配','账号价值分析','账号对比','皮肤稀缺性分析']))
NOTICE='仅作课程研究：公开挂牌价不是成交价，可能已过期或撤下；账号转让可能违反游戏服务协议，并存在找回、封禁等风险。系统不提供购买、出售或账号登录服务。'


def parse_number(s):
    if s.isdigit(): return int(s)
    m={'零':0,'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
    total=0;n=0
    for c in s:
        if c in m:n=m[c]
        elif c in '十百千':total+=(n or 1)*{'十':10,'百':100,'千':1000}[c];n=0
        else:return None
    return total+n

NUM=r'(\d+|[零一二两三四五六七八九十百千]+)'

def features(text):
    q=unicodedata.normalize('NFKC',text)
    out={}
    vip=re.search(r'(?:贵族|贵|[vV])\s*(10|[0-9]|十|[一二三四五六七八九])',q)
    if vip:out['vip']=parse_number(vip[1])
    kinds={'collector':r'(?:荣耀典藏|典藏)(?:皮肤)?','legend':r'(?<!珍品)(?<!星)(?:普通)?传说(?:皮肤)?','epic':r'史诗(?:皮肤)?','unmatch':r'(?<!珍品)无双(?:皮肤)?','heroes':r'英雄','skins':r'(?:总皮肤(?:数量)?|皮肤总数|皮肤数量|皮肤|皮)(?![肤\u4e00-\u9fff])'}
    # first extract specialized quantities; remove matched phrases to avoid mistaking 2个典藏皮肤 for total.
    rest=q
    for k,kind in kinds.items():
        p=re.search(NUM+r'\s*(?:个|款|套|位|件)?\s*'+kind,rest)
        if not p:
            p=re.search(kind+r'\s*[:：有共]?\s*'+NUM,rest)
        if p:
            val=parse_number(p[1]);
            if val is not None:out[k]=val;rest=rest[:p.start()]+' '+rest[p.end():]
    # colloquial "300皮肤的号" (allow trailing Chinese).
    if 'skins' not in out:
        p=re.search(NUM+r'\s*(?:个|款)?\s*(?:皮肤|皮)(?!肤)',rest)
        if p:out['skins']=parse_number(p[1])
    for s,alts in [('安卓QQ',('安卓qq','安卓q','安卓手q')),('苹果QQ',('苹果qq','苹果q','果q','iosqq')),('安卓微信',('安卓微信','安卓wx')),('苹果微信',('苹果微信','苹果wx','ios微信'))]:
        if any(a in q.lower() for a in alts):out['server']=s;break
    return out


def budget(text):
    q=unicodedata.normalize('NFKC',text).replace(',','')
    p=re.search(r'(?:预算|不超过|最多花|不高于|最高|不到|低于|以内|不超)\s*'+NUM+r'\s*(万|千|[kK])?\s*(?:元|块|人民币)?',q)
    if not p:p=re.search(NUM+r'\s*(万|千|[kK])?\s*(?:元|块|人民币)(?:钱)?',q)
    if not p: return None
    n=parse_number(p[1]);return n*{'万':10000,'千':1000,'k':1000,'K':1000,None:1}[p[2]] if n is not None else None


def load_market():
    return json.loads((DATA/'accounts_market.json').read_text(encoding='utf-8-sig'))


def validate(rows):
    if not isinstance(rows,list):raise ValueError('需要记录数组')
    out=[];seen=set()
    for x in rows:
        if not isinstance(x,dict):raise ValueError('记录必须是对象')
        r=dict(x)
        for k in FIELDS:
            v=r.get(k)
            if v in ('',None):r[k]=None;continue
            v=float(v)
            if not math.isfinite(v) or v<0 or v!=int(v) or (k=='vip' and v>10):raise ValueError(f'无效字段 {k}')
            r[k]=int(v)
        r['price']=float(r['price'])
        if not math.isfinite(r['price']) or r['price']<=0 or r['skins'] is None:raise ValueError('必须有正挂牌价及皮肤总数')
        if not str(r.get('source','')).startswith(('https://','http://')):raise ValueError('必须提供公开来源网址')
        date.fromisoformat(r['observed_date'])
        if r.get('listed_date'):date.fromisoformat(r['listed_date'])
        r['price_type']='挂牌价';r['platform']=str(r.get('platform') or '其他')
        if r.get('server') not in SERVERS:r['server']='未知'
        names=r.get('named_skins',[])
        r['named_skins']=[s.strip() for s in (names.split('|') if isinstance(names,str) else names) if isinstance(s,str) and s.strip()]
        # snapshots with same configuration + price + platform may duplicate; conservative deduplication.
        sig=(r['platform'],r['server'],r['price'],*(r[k] for k in FIELDS))
        if sig in seen:continue
        seen.add(sig);out.append(r)
    return out


def import_market(content,filename):
    text=content.decode('utf-8-sig')
    rows=json.loads(text) if filename.endswith('.json') else list(csv.DictReader(io.StringIO(text)))
    return validate(rows)


def estimate(f,rows,k=5):
    keys=[x for x in FIELDS if f.get(x) is not None]
    if 'skins' not in keys or len(keys)<2:return {'reason':'请至少提供皮肤总数及一个其他配置（如贵族、典藏数量）。','neighbors':[]}
    if any(f[x]<0 for x in keys) or any(f[x]>f['skins'] for x in ('collector','legend','epic','unmatch') if x in f):return {'reason':'配置数量有误，请核对。','neighbors':[]}
    pool=[r for r in rows if not f.get('server') or r['server']==f['server']]
    if pool and not min(r['skins'] for r in pool)<=f['skins']<=max(r['skins'] for r in pool):
        return {'reason':'皮肤总数超出该区服已收录的样本范围，不作外推估价。','neighbors':[]}
    near=[]
    for r in pool:
        # do not impute missing count as zero; require at least 2 shared fields and 2/3 weighted coverage.
        common=[x for x in keys if r.get(x) is not None]
        coverage=sum(WEIGHTS[x] for x in common)/sum(WEIGHTS[x] for x in keys)
        if 'skins' not in common or len(common)<2 or coverage<.66:continue
        dist=(sum(WEIGHTS[x]*((r[x]-f[x])/SCALES[x])**2 for x in common)/sum(WEIGHTS[x] for x in common))**.5 + .5*(1-coverage)
        if dist<=1.0 and abs(r['skins']-f['skins'])<=max(60,f['skins']*.35):near.append((dist,r))
    near=sorted(near,key=lambda x:x[0])[:k]
    if len(near)<3:return {'reason':'符合相似度和字段覆盖要求的样本不足3条，不输出估价。','neighbors':near}
    ps=[r['price'] for _,r in near]
    return {'median':statistics.median(ps),'low':min(ps),'high':max(ps),'neighbors':near,'reason':'小样本参考挂牌中位数及最小—最大范围，非预测置信区间。'}


def select_market(rows,f,maximum=None,q=''):
    # Explicit quantity filters default to approximate for market, minimum for budget if marked 以上/至少.
    result=[]
    for r in rows:
        if f.get('server') and r['server']!=f['server']:continue
        if maximum is not None and r['price']>maximum:continue
        good=True
        for k in FIELDS:
            if k not in f:continue
            v=r.get(k);n=f[k]
            if v is None:good=False;break
            if k=='skins':
                if any(s in q for s in ('以上','至少','不少于','超过')):good &= v>n if '超过' in q else v>=n
                elif any(s in q for s in ('以下','以内','不到','少于')) and maximum is None:good &= v<n if ('不到' in q or '少于' in q) else v<=n
                else:good &= abs(v-n)<=max(20,n*.2)
            else:good &= v>=n if ('至少' in q or '以上' in q) else v==n
        if good:result.append(r)
    return sorted(result,key=lambda r:r['price'])


def named_catalog(q,catalog):
    t=normalize(q);hits=[r for r in catalog if len(normalize(r['skin']))>=2 and normalize(r['skin']) in t]
    return [r for r in hits if not any(normalize(r['skin'])!=normalize(x['skin']) and normalize(r['skin']) in normalize(x['skin']) for x in hits)]


def named_market(rows,names):
    return [r for r in rows if all(normalize(n) in {normalize(s) for s in r.get('named_skins',[])} for n in names)]


def account_gate(q):
    return bool(re.search(r'账号|帐号|买号|卖号|估价|估值|出号|收号|二手号|\d+\s*皮肤的号|[vV]\d+.*号|这个号|我的号|[ABab]号|稀缺性|稀有度|值钱|皮肤.*稀有|[vV]\d+.*(?:多少钱|值多少)|[零一二两三四五六七八九十百千]+(?:个|款)?皮肤.*号',q))


def route(q,model=None,index=None):
    if any(w in q for w in ('账号对比','两个号','两个账号','哪个号','哪个账号','哪个更划算','A号','B号','a号','b号')):return 'compare',None
    if any(w in q for w in ('稀有','稀缺','绝版')) and not any(w in q for w in ('多少钱','估价','挂牌','行情','预算')):return 'rarity',None
    if any(w in q for w in ('价值影响','影响价值','影响估价','值钱','保值','价值分析','决定账号')):return 'value',None
    if any(w in q for w in ('预算','元以内','块以内','能买到','能找到')):return 'budget',None
    if any(w in q for w in ('均价','行情','平均','挂牌','一般','通常','市场')):return 'market',None
    if any(w in q for w in ('估价','估值','值多少','能卖','出多少','卖多少钱','值多少钱','卖多少')):return 'estimate',None
    if model is not None and index is not None:
        labels,mat=index;scores=mat@model.encode(q,normalize_embeddings=True);i=int(scores.argmax())
        if float(scores[i])>=.55:return labels[i],float(scores[i])
    return None,None


def build_intents(model):
    pairs=[(k,s) for k,qs in INTENTS.items() for s in qs]
    return [k for k,s in pairs],model.encode([s for k,s in pairs],normalize_embeddings=True,show_progress_bar=False)


def comparison_parts(q):
    q=re.sub(r'^[\s]*(?:对比|比较)\s*','',q)
    parts=re.split(r'[；;]|(?:，|,)?\s*(?:和|与|对比|相比)\s*(?=(?:[ABab](?:号|账号)?|另一个|第二个|[vV]\d|贵族|\d+\s*(?:个|款)?皮))|(?=[Bb](?:号|账号|[：:]))',q,maxsplit=1)
    return [p.strip(' ，,；;') for p in parts if p.strip(' ，,；;')]
