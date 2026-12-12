"""HonorSkinQA V6: BERT retrieval with official catalog, community snapshots and historical prices."""
import json
import re
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
MODEL = 'BAAI/bge-small-zh-v1.5'
OFFICIAL = 'https://pvp.qq.com/zlkdatasys/heroskinlist.json'


def read(name, default=None):
    p = DATA / name
    if not p.exists():
        p = ROOT / name
    return json.loads(p.read_text(encoding='utf-8-sig')) if p.exists() else default


def date(s):
    try:
        return datetime.strptime(str(s), '%Y%m%d').strftime('%Y-%m-%d')
    except (ValueError, TypeError):
        return ''


def url(s):
    s = s or ''
    return 'https:' + s if s.startswith('//') else s


def build_catalog():
    raw = read('heroskinlist.json', {})
    if 'pflb20_3469' not in raw:
        raise ValueError('未找到有效的 heroskinlist.json')
    rows = {}
    fields = {'quality':'pfpzlb_3289','description':'yjhjsl_5003','obtain':'hqfs_8609','image':'fmlb_4536','detail':'pcljlb_9272','gif':'pfgift_4455','video_id':'spvidl_6663'}
    for x in raw['pflb20_3469']:
        key = (x['yxmclb_9965'].strip(), x['pfmclb_7523'].strip())
        r = rows.setdefault(key, {'hero':key[0],'skin':key[1],'official':True,'source':OFFICIAL})
        for k,f in fields.items():
            v = x.get(f) or ''
            if v and not r.get(k):
                r[k] = url(v) if k in ('image','detail','gif') else v
        if date(x.get('sxsjlb_1516')) and not r.get('date'):
            r['date'] = date(x['sxsjlb_1516'])
    # Older hero list: skip first/default slot unless already independently listed as a skin.
    for x in read('herolist.json', []):
        for name in (x.get('skin_name') or '').split('|')[1:]:
            key = (x['cname'], name.strip())
            if key[1]:
                rows.setdefault(key, {'hero':key[0],'skin':key[1],'official':False,'source':'https://pvp.qq.com/web201605/js/herolist.json'})
    # Supplemental desktop skin announcements: exact hero + skin title only, no fuzzy joining.
    for x in (read('skin_details_raw.json', {}) or {}).get('pcblzlby_c6', []):
        title = x.get('pcblzlbybt_d3','')
        if '-' not in title:
            continue
        skin, hero = (s.strip() for s in title.rsplit('-',1))
        r = rows.get((hero,skin))
        if r is None:
            continue
        if not r.get('description') and x.get('pfld_45'):
            r['description'] = x['pfld_45']
        if not r.get('date') and date(x.get('sxsj_24')):
            r['date'] = date(x['sxsj_24'])
        if not r.get('detail') and x.get('pcblzlbyxqydz_c4'):
            r['detail'] = url(x['pcblzlbyxqydz_c4'])
    return list(rows.values())


# Verified small seed dataset; append more records in data/discounts.json and data/reviews.json.

from core.seed_data import DISCOUNTS, NEW_DISCOUNTS, REVIEWS, NEW_REVIEWS
# V6: imported community rating snapshot, faceted knowledge browsing and BERT intent retrieval.
import unicodedata
from collections import Counter
COMMUNITY='https://docs.qq.com/sheet/DVnBmUXpBRnVVRWpG'

def normalize(s):
    return re.sub(r'[^\w\u4e00-\u9fff]+','',unicodedata.normalize('NFKC',str(s)).casefold()).replace('_','')

def key(r): return normalize(r['hero']),normalize(r['skin'])

def sample_min(s):
    if not s or '以下' in s: return 0
    m=re.search(r'\d+',s)
    return int(m[0]) if m else 0

def quality_group(s):
    if '珍品无双' in s: return '珍品无双'
    if '珍品传说' in s: return '珍品传说'
    if '典藏' in s: return '典藏'
    if '无双' in s: return '无双'
    if '史诗' in s and '勇者' in s: return '勇者/史诗'
    for x in ('传说','史诗','勇者'):
        if x in s: return x
    return s

def load_knowledge():
    raw=read('community_ratings.json',{}) or {}
    rs=raw.get('ratings',[]); articles=raw.get('articles',[])
    if not rs: raise ValueError('缺少 data/community_ratings.json，请完整解压V6升级包。')
    catalog={}
    for r in build_catalog():
        old=catalog.setdefault(key(r),r.copy())
        for f,v in r.items():
            if v and not old.get(f):old[f]=v
        if r.get('official'):old['official']=True
    # The workbook's version-specific records remain separate; never merge old/new editions.
    for c in rs:
        r=catalog.setdefault(key(c),dict(hero=c['hero'],skin=c['skin'],official=False,source=c.get('source') or COMMUNITY))
        r['community']=c
        for f in ('quality','date'):
            if c.get(f) and not r.get(f):
                r[f]=c[f]; r[f+'_source']='社区整理表'
        for f in ('role','limited','tag','series','cp','collab'):
            r[f]=c.get(f)
    for x in read('profiles_v6.json',[]) or []:
        r=catalog.setdefault(key(x),{'hero':x['hero'],'skin':x['skin'],'official':False,'source':x['source']})
        for f,v in x.items():
            if v and not r.get(f):r[f]=v
    ds={}
    for d in DISCOUNTS+NEW_DISCOUNTS+(read('discounts.json',[]) or [])+(read('discounts_v6.json',[]) or []):
        ds[(key(d),d.get('period'),d.get('sale'),d.get('event'))]=d
        catalog.setdefault(key(d),dict(hero=d['hero'],skin=d['skin'],official=False,source=d.get('source','')))
    reviews=REVIEWS+NEW_REVIEWS+(read('reviews.json',[]) or [])+(read('reviews_v6.json',[]) or [])
    # supplement explicit historical flash-sale descriptions, no inferred regular price or date.
    known={key(d) for d in ds.values() if d.get('sale')==60}
    for r in list(catalog.values()):
        if '60点券限时秒杀' in r.get('obtain','') and key(r) not in known:
            d=dict(hero=r['hero'],skin=r['skin'],original=None,sale=60,period='官网图鉴记录，起止日期未核实',event='限时秒杀',source=OFFICIAL)
            ds[(key(d),d['period'],60,d['event'])]=d
    return list(catalog.values()),list(ds.values()),reviews,articles

def match_names(q, names):
    nq=normalize(q); found={n for n in names if normalize(n) and normalize(n) in nq}
    return sorted([n for n in found if not any(n!=m and normalize(n)!=normalize(m) and normalize(n) in normalize(m) for m in found)],key=lambda n:(nq.find(normalize(n)),-len(n)))

def has_skin_phrase(q,n):
    return any(x in q for x in (n+'是谁的皮肤',n+'是哪个英雄的皮肤',n+'这款皮肤',n+'皮肤图片',n+'的原画'))

# BERT encodes these natural-language prototypes and matches user intent in embedding space.
INTENTS={
 'profile':['介绍这款皮肤','这款皮肤是什么样的','皮肤详细信息','皮肤资料'],
 'owner':['这是谁的皮肤','属于哪个英雄'],
 'image':['给我看看皮肤原画','皮肤图片','皮肤长什么样'],
 'list':['有哪些皮肤','皮肤大全','皮肤列表'],
 'count':['有多少款皮肤','皮肤数量是多少'],
 'quality':['皮肤是什么品质','这款皮肤什么级别'],
 'date':['皮肤什么时候上线','哪一年推出的'],
 'obtain':['怎么获得这款皮肤','获取途径是什么'],
 'description':['皮肤有什么特色','皮肤背景简介'],
 'score':['玩家对这款皮肤评分如何','皮肤口碑怎么样','社区打了几分'],
 'limited':['是不是限定皮肤','限时出售吗'],
 'series':['属于什么系列','皮肤主题是什么'],
 'collab':['与哪个IP联动','皮肤联动合作对象'],
 'cp':['是不是情侣皮肤','这款皮肤是CP皮吗'],
 'price':['以前多少钱','历史折扣价格是多少','曾经最低多少钱'],
 'recommend':['哪款皮肤值得买','哪个皮肤更好看','推荐高评分皮肤'],
 'compare':['两款皮肤有什么区别','对比两款皮肤的属性'],
 'unsupported':['天气怎么样','如何修改密码','今天股市如何','英雄技能怎么连招','怎么上分','几点了']}

def make_qa(rows):
    out=[]
    fields={'owner':'是谁的皮肤','profile':'介绍一下这款皮肤','image':'原画图片','quality':'是什么品质','date':'什么时候上线','obtain':'怎么获得','description':'有什么特色','score':'虎扑评分多少','limited':'是不是限定','series':'是什么系列','collab':'和哪个IP联动','cp':'是不是CP皮肤'}
    for r in rows:
        for typ,t in fields.items():
            # Add unsupported-attribute templates too so that missing data does not cause wrong intent.
            out.append(dict(question=f"{r['hero']}的{r['skin']}{t}",type=typ,hero=r['hero'],skin=r['skin'],entity=r['skin']))
    for h in sorted({r['hero'] for r in rows}):
        for typ,t in [('list','有哪些皮肤'),('count','有多少款皮肤'),('image','皮肤图鉴')]:
            out.append(dict(question=h+t,type=typ,hero=h,skin='',entity=h))
    return out

def filter_rows(rows,hero='',quality='',year='',limited='',role='',tag='',series='',collab='',cp=False,min_score=0,min_votes=0,rating_year=''):
    result=[]
    for r in rows:
        c=r.get('community',{})
        if hero and r['hero']!=hero: continue
        if quality and quality_group(r.get('quality',''))!=quality: continue
        if year and not r.get('date','').startswith(str(year)): continue
        if limited and r.get('limited')!=limited: continue
        if role and r.get('role')!=role: continue
        if tag and tag not in (r.get('tag') or ''): continue
        if series and series not in (r.get('series') or ''): continue
        if collab and (not r.get('collab') or collab!='全部联动' and collab not in r['collab']): continue
        if cp and not r.get('cp'): continue
        if min_score and c.get('score',-1)<min_score: continue
        if min_votes and sample_min(c.get('sample',''))<min_votes: continue
        if rating_year and not c.get('rating_date','').startswith(str(rating_year)): continue
        result.append(r)
    return result

def current_day(): return datetime.now(timezone(timedelta(hours=8))).date().isoformat()
def active(d,today): return bool(d.get('start') and d.get('end') and d['start']<=today<=d['end'])

def rank_scores(rows,ascending=False):
    return sorted([r for r in rows if r.get('community')],key=lambda r:(r['community']['score'],sample_min(r['community']['sample'])),reverse=not ascending)

