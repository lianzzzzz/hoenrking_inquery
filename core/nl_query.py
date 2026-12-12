"""Structured natural-language query helpers. BERT supplies semantic intent; rules preserve numeric facts."""
import re
from collections import Counter
from datetime import date, timedelta

ALIASES={'阿离':'公孙离','猴子':'孙悟空','猴哥':'孙悟空','鲁班':'鲁班七号','小鲁班':'鲁班七号','大小姐':'孙尚香','昭君':'王昭君','老虎':'裴擒虎','二哈':'成吉思汗','香香':'孙尚香'}
PROTOTYPES={
 'rank':['口碑最好的皮肤推荐','大家最喜欢哪个皮肤','哪款更值得入手','玩家打分最高的皮肤','哪款皮肤风评最好'],
 'price':['这款皮肤要花多少钱','历史上卖到过什么价格','什么时候有优惠活动','曾经最便宜能多少钱买到'],
 'obtain':['这款皮肤怎么拿到手','从哪里弄到这个皮肤','能不能免费获取皮肤','怎样解锁这款外观'],
 'date':['这款皮肤哪天出的','最初什么时候推出的','这皮肤是哪一年的'],
 'quality':['这款外观是什么级别','这款皮肤属于什么档次','皮肤规格是什么'],
 'owner':['这个皮肤是谁的','哪个角色拥有这款外观'],
 'image':['想看看这款皮肤的样子','给我展示皮肤原画','展示皮肤外观图片'],
 'count':['一共有几款皮肤','皮肤的数量是多少','这个英雄出了多少个皮肤'],
 'list':['这个英雄都出了些什么皮肤','这个英雄的所有外观','有哪些皮肤可供选择'],
 'description':['这个皮肤讲的是什么故事','这款皮肤的设计理念是什么','介绍这个皮肤的背景和特色'],
 'style':['想找符合我审美风格的皮肤','推荐具有某种主题风格的外观','喜欢某类主题的皮肤'],
 'score':['社区给这款皮肤打了多少分','这款皮肤玩家口碑如何','这款皮肤的评价怎么样'],
 'limited':['这款皮肤是限时还是常驻','是不是限定皮肤'],
 'series':['这款皮肤是哪个系列的','属于什么皮肤主题系列'],
 'collab':['这款皮肤与哪个IP合作','这款皮肤是什么联名'],
 'profile':['想了解这个皮肤','介绍一下这款皮肤的基本信息'],
 'unsupported':['今天的天气怎么样','怎样玩好这个英雄的技能','英雄出装铭文推荐','其他游戏的问题','如何修改密码']}

def alias(q, heroes):
    # Preserve recognized names, only expand aliases not inside longer official names.
    for a,b in sorted(ALIASES.items(),key=lambda p:-len(p[0])):
        if b not in heroes:continue
        if a=='鲁班' and ('鲁班大师' in q or '鲁班七号' in q):continue
        if a in q and b not in q:q=q.replace(a,b)
    return q

def number(s):
    if s.isdigit():return int(s)
    vals={'零':0,'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
    if '十' in s:
        a,b=s.split('十',1);return (vals.get(a,1)*10+vals.get(b,0))
    return vals.get(s,0)

def top_n(q):
    m=re.search(r'(?:前|top\s*|TOP\s*|排名前|排行前|推荐)([0-9一二两三四五六七八九十]+)\s*(?:名|款|个)?',q)
    return min(100,max(1,number(m[1]))) if m else None

def constraints(q,today):
    c={}
    # Score ranges / inclusive and exclusive inequalities.
    m=re.search(r'(\d+(?:\.\d+)?)\s*(?:分)?\s*(?:到|至|[-~～])\s*(\d+(?:\.\d+)?)\s*分',q)
    if m:c.update(score_lo=float(m[1]),score_hi=float(m[2]))
    else:
        for pat,field,strict in [(r'(?:超过|高于|大于)\s*(\d+(?:\.\d+)?)\s*分','score_lo',True),(r'(\d+(?:\.\d+)?)\s*分\s*(?:以上|及以上|起)','score_lo',False),(r'(?:至少|不低于|达到|满)\s*(\d+(?:\.\d+)?)\s*分','score_lo',False),(r'(?:低于|不到|小于)\s*(\d+(?:\.\d+)?)\s*分','score_hi',True),(r'(\d+(?:\.\d+)?)\s*分\s*(?:以下|及以下)','score_hi',False),(r'(?:不超过|最多|至多)\s*(\d+(?:\.\d+)?)\s*分','score_hi',False)]:
            m=re.search(pat,q)
            if m:c[field]=float(m[1]);c[field+'_strict']=strict
    # Absolute year intervals; relative time uses China calendar date.
    years=re.findall(r'20\d{2}',q)
    if len(years)>=2:c['year_lo'],c['year_hi']=sorted(years[:2])
    elif years:
        y=years[0]
        if '之后' in q or '以后' in q:c['year_lo']=str(int(y)+1)
        elif '之前' in q or '以前' in q:c['year_hi']=str(int(y)-1)
        else:c['year_lo']=c['year_hi']=y
    elif '去年' in q:c['year_lo']=c['year_hi']=str(int(today[:4])-1)
    elif '今年' in q or '本年' in q:c['year_lo']=c['year_hi']=today[:4]
    m=re.search(r'最近\s*(\d+)\s*天',q)
    if m:c['date_lo']=(date.fromisoformat(today)-timedelta(days=int(m[1]))).isoformat()
    elif '最近一个月' in q or '近一个月' in q:c['date_lo']=(date.fromisoformat(today)-timedelta(days=30)).isoformat()
    elif '这个月' in q or '本月' in q:c['date_lo']=today[:7]+'-01'
    elif '上个月' in q or '上月' in q:
        last=date.fromisoformat(today[:7]+'-01')-timedelta(days=1);c['date_lo']=last.isoformat()[:7]+'-01';c['date_hi']=last.isoformat()
    m=re.search(r'(?:预算(?:是|为|只有)?|不超过|最多|低于|不到|至多)\s*(\d+)\s*点券',q) or re.search(r'(\d+)\s*点券\s*(?:以内|以下|之内|以下的)',q)
    if m:c['budget']=int(m[1])
    m=re.search(r'(\d+)\s*元\s*(?:以内|以下|之内)',q) or re.search(r'预算(?:是|为|只有)?\s*(\d+)\s*元',q)
    if m:c['budget']=int(m[1])*10;c['yuan']=True
    m=re.search(r'(?:至少|超过|大于|不少于)\s*(\d+)\s*人',q) or re.search(r'(\d+)\s*人\s*(?:以上|及以上)',q)
    if m:c['votes']=int(m[1])
    return c

def date_matches(value,c):
    if not any(k in c for k in ('year_lo','year_hi','date_lo','date_hi')):return True
    if not value:return False
    return (not c.get('year_lo') or value[:4]>=c['year_lo']) and (not c.get('year_hi') or value[:4]<=c['year_hi']) and (not c.get('date_lo') or value>=c['date_lo']) and (not c.get('date_hi') or value<=c['date_hi'])

def score_matches(s,c):
    if not any(k in c for k in ('score_lo','score_hi')):return True
    if s is None:return False
    if 'score_lo' in c and (s<c['score_lo'] or (c.get('score_lo_strict') and s==c['score_lo'])):return False
    if 'score_hi' in c and (s>c['score_hi'] or (c.get('score_hi_strict') and s==c['score_hi'])):return False
    return True

def followup(q,previous,has_entities):
    if not previous or has_entities:return q,False
    if re.search(r'^(那|然后|再|另外|它|这个|这款|这些|其中|刚才|上面|他|她|有没有更)',q) or re.fullmatch(r'(?:多少钱|评分多少|什么品质|什么时候出的|怎么买|怎么获得|好看吗|限定吗|手感呢|图片呢|价格呢|评分呢)[？?]?',q):
        context=previous.get('scope','')
        if context:return context+' '+q,True
    return q,False
