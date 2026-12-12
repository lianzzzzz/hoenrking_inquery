"""HonorSkinQA V7 — Streamlit entry point and question routing."""
import json
import re
from collections import defaultdict, Counter
from datetime import datetime, timedelta
from urllib.request import Request, urlopen
from core.knowledge import (ROOT, DATA, MODEL, OFFICIAL, COMMUNITY, INTENTS, read,
    normalize, key, sample_min, quality_group, load_knowledge, make_qa,
    match_names, has_skin_phrase, filter_rows, current_day, active, rank_scores)
from core.semantic import build_index
from core import account_market, account_ui

def main():
    import streamlit as st
    import numpy as np
    from sentence_transformers import SentenceTransformer
    st.set_page_config(page_title='王者荣耀皮肤知识问答 V7',page_icon='🎮',layout='wide')
    st.title('王者荣耀 · 皮肤知识问答系统')
    st.caption('BERT 语义检索 / 皮肤图鉴 / 社区评分 / 历史价格 / 多维筛选')
    st.sidebar.caption('公网演示版 · 知识库为只读快照，访客不能修改。')
    @st.cache_resource(show_spinner='加载知识库、BERT并建立索引…')
    def load():
        return build_index()
    try: rows,ds,reviews,articles,qa,model,mat,intents,imat,word,dmat,amat=load()
    except Exception as e: st.error(str(e)); st.stop(); return
    @st.cache_resource(show_spinner=False)
    def market_index(_model):
        return account_market.build_intents(_model)
    account_index=market_index(model)
    events=read('events_v6.json',[]) or []
    today=current_day(); scored=[r for r in rows if r.get('community')]
    byhero=defaultdict(list)
    for r in rows: byhero[r['hero']].append(r)
    st.sidebar.metric('皮肤知识记录（含旧版）',len(rows)); st.sidebar.metric('社区评分',len(scored)); st.sidebar.metric('问答候选条目',len(qa)); st.sidebar.metric('历史价格记录',len(ds)); st.sidebar.metric('评述文章索引',len(articles))
    st.sidebar.metric('获取活动记录',len(events)); st.sidebar.metric('官方视频标识',sum(bool(r.get('video_id')) for r in rows))
    st.sidebar.caption('评分表是离线快照，单条评分有各自日期；价格仅来自已收录公告。')
    st.sidebar.caption('BERT语义检索'+(' + 静态词向量辅助' if word else '（静态词向量未启用）'))
    if (DATA/'catalog_updated.txt').exists(): st.sidebar.caption('图鉴刷新日期：'+(DATA/'catalog_updated.txt').read_text(encoding='utf-8'))
    def short(r):
        c=r.get('community',{}); return {'英雄':r['hero'],'皮肤':r['skin'],'品质':r.get('quality','未知'),'上线日期':r.get('date','未知'),'评分':c.get('score'),'评分人数':c.get('sample','未知'),'评分日期':c.get('rating_date','未知'),'限定':r.get('limited') or '未知','系列':r.get('series') or '未知','联动':r.get('collab') or '—'}
    def gallery(items,limit=12):
        if not items: st.info('没有符合条件的已收录记录。'); return
        st.caption(f'匹配 {len(items)} 条；展示前 {min(len(items),limit)} 条图片，完整结果见表格。')
        for i in range(0,min(len(items),limit),3):
            for col,r in zip(st.columns(3),items[i:i+3]):
                with col:
                    st.markdown(f"**{r['hero']} · {r['skin']}**")
                    if r.get('image'): st.image(r['image'])
                    else: st.caption('暂无官方图片')
                    c=r.get('community',{})
                    if c: st.markdown(f"⭐ **{c['score']:.2f}/10** · {c['sample']} · {c['rating_date']}")
                    for f,l in [('quality','品质'),('date','上线日期'),('limited','限定'),('tag','标签'),('series','系列'),('collab','联动'),('obtain','图鉴记载的获取方式')]:
                        if r.get(f): st.caption(f"{l}：{r[f]}"+('（社区补充）' if r.get(f+'_source') else ''))
                    if r.get('description'): st.write(r['description'])
                    if r.get('date','')>today: st.caption('公告计划上线，尚未到日期')
                    if r.get('detail'): st.markdown(f"[官方详情]({r['detail']})")
                    if r.get('video_id') and re.fullmatch(r'[A-Za-z0-9]+',r['video_id']): st.markdown(f"[腾讯视频（由图鉴视频ID生成）](https://v.qq.com/x/page/{r['video_id']}.html)")
                    if r.get('gif'): st.markdown(f"[官方动图]({r['gif']})")
                    if c: st.markdown(f"[虎扑原投票]({c['source']})" if c.get('source') else f"[社区评分原表]({COMMUNITY})")
    def show(items,limit=12):
        if not items: st.info('未收录符合条件的资料。'); return
        st.dataframe([short(r) for r in items],hide_index=True,use_container_width=True); gallery(items,limit)
    def select_related(items,selected):
        keys={key(r) for r in selected}; return [x for x in items if key(x) in keys]
    def prices(items,only_active=False,maximum=None):
        if only_active: items=[d for d in items if active(d,today)]
        if maximum is not None: items=[d for d in items if d.get('sale',float('inf'))<=maximum]
        st.caption('历史活动价并非实时商城价；有效状态按公告日期判断。限时券、返场等可能有额外条件。')
        if not items: st.info('未收录符合条件的价格公告，不代表没有活动。'); return
        st.write(f"共 {len(items)} 条公告价格，已收录最低价 {min(d['sale'] for d in items)} 点券。")
        for d in sorted(items,key=lambda x:x.get('start',''),reverse=True):
            o=d.get('original'); p=d['sale']; state='公告有效期内' if active(d,today) else '已结束' if d.get('end') and d['end']<today else '时间未核实/尚未开始'
            st.markdown(f"**{d['hero']} · {d['skin']}**　{str(o)+' → ' if o else ''}{p} 点券"+(f'（{p/o*10:.2f}折）' if o else ''))
            st.caption(f"{d['period']} · {d['event']} · {state} · [来源]({d['source']})")
    def semantic_recommend(q,selected):
        keys={key(r) for r in selected}; v=model.encode(q,normalize_embeddings=True); sims=dmat@v
        ids=[i for i,r in enumerate(rows) if key(r) in keys and any(r.get(f) for f in ('description','tag','series','collab'))]
        ids=sorted(ids,key=lambda i:float(sims[i]),reverse=True)[:12]
        st.caption('BERT 对官方简介及社区主题标签做语义检索，结果是文本相关性建议，不是客观审美或视觉识别。')
        if not ids: st.info('缺少可供语义匹配的简介或标签。'); return
        st.dataframe([{**short(rows[i]),'BERT相关性':round(float(sims[i]),4)} for i in ids],hide_index=True,use_container_width=True)
        gallery([rows[i] for i in ids])
    def evaluations(selected):
        ranked=rank_scores(selected)
        if ranked:
            st.caption('按同一份虎扑社区评分表排序；评分人数为原表区间，不是精确人数。评分日期不同，不代表当前实时排名。')
            show(ranked)
        else: st.info('该范围没有收录虎扑评分。')
        extra=[r for r in select_related(reviews,selected) if '虎扑综合评分（独立榜单）' not in r.get('kind','')]
        if extra:
            with st.expander('其他历史投票与个人评述（不同来源，不合并打分）'):
                for r in extra: st.markdown(f"**{r['hero']} · {r['skin']}**　{r['kind']}：{r['text']} · {r['date']} · [来源]({r['source']})")
    def event_status(e):
        if e['start']>today: return '尚未开始（公告计划）'
        if e.get('end') and e['end']<today: return '已结束'
        if e.get('end'): return '公告有效期内'
        return '公告记载长期/未注明截止，当前状态未核实'
    def show_events(items):
        st.caption('仅显示已收录公告，不保证商城实时状态；概率获取不等于必得。')
        if not items: st.info('没有收录符合条件的获取活动。'); return
        for e in sorted(items,key=lambda x:x['start'],reverse=True):
            st.markdown(f"**{e['hero']} · {e['skin']}**　{e['kind']}｜{event_status(e)}")
            st.write(e['text'])
            st.caption(f"{e['start']} 至 {e.get('end') or '未注明截止'} · [来源]({e['source']})")
    def show_reviews(items,mode):
        st.caption('独立榜单/社区票选快照，不与主评分表合并；未收录不代表评价低。')
        if not items: st.info('没有对应专项评价。'); return
        if mode=='手感': items=sorted(items,key=lambda r:r.get('score',0),reverse=True)
        for r in items:
            st.markdown(f"**{r['hero']} · {r['skin']}**　{r['text']} · {r['date']} · [来源]({r['source']})")
    def review_search(q,items):
        if not items: st.info('暂无相关评价正文或摘要。');return
        texts=[r['hero']+' '+r['skin']+' '+r['kind']+' '+r['text'] for r in items]
        scores=model.encode(texts,normalize_embeddings=True)@model.encode(q,normalize_embeddings=True)
        show_reviews([items[i] for i in scores.argsort()[::-1][:15]],'语义')
    def infer(q,selected,has_skin):
        # Entity-constrained BERT retrieval; prototypes are fallback for query types not in the candidate index.
        v=model.encode(q,normalize_embeddings=True); scores=mat@v
        if word:
            ws,_,used=word.score(q)
            if ws is not None and used:
                mask=np.isfinite(ws); scores[mask]=.9*scores[mask]+.1*ws[mask]
        keys={key(r) for r in selected}; heroes={r['hero'] for r in selected}
        ids=[i for i,x in enumerate(qa) if (has_skin and x['skin'] and key(x) in keys) or (not has_skin and not x['skin'] and x['hero'] in heroes)]
        if ids:
            i=max(ids,key=lambda i:float(scores[i])); return qa[i]['type'],float(scores[i]),qa[i]['question']
        s=imat@v; i=int(s.argmax()); return intents[i][0],float(s[i]),intents[i][1]
    def answer(q):
        for a,b in [('阿离','公孙离'),('猴子','孙悟空'),('鲁班','鲁班七号')]:
            if a=='鲁班' and ('鲁班七号' in q or '鲁班大师' in q): continue
            if a in q:q=q.replace(a,b)
        # Match skin names first, then mask them while detecting hero names inside other words.
        skin_names={r['skin'] for r in rows}
        ss=match_names(q,skin_names)
        # A name that is also a hero is a skin only when no other skin or hero context is evident.
        ss=[n for n in ss if n not in byhero or (len(ss)==1 and has_skin_phrase(q,n))]
        masked=normalize(q)
        for n in ss: masked=masked.replace(normalize(n),' ')
        hs=match_names(masked,byhero)
        selected=[r for r in rows if (not hs or r['hero'] in hs) and (not ss or r['skin'] in ss)]
        if (hs or ss) and not selected: st.warning('英雄与皮肤名称不匹配，请核对。'); return
        if ss and not hs and len({r['hero'] for r in selected})>1: st.caption('该皮肤名称对应多个英雄，以下保留所有匹配项。')
        has=lambda *w:any(x in q for x in w)
        if has('技能连招','铭文','出装','上分','技能伤害','英雄技能') and not has('皮肤','特效'):
            st.info('当前知识库专注于皮肤，暂未收录英雄玩法。'); return
        # Explicit constraints for numerical, time, or multi-attribute questions.
        year=re.search(r'(20\d{2})年?',q)
        quality=next((x for x in ('珍品无双','珍品传说','荣耀典藏','典藏','无双','传说','史诗','勇者') if x in q),None)
        if quality=='荣耀典藏': quality='典藏'
        minscore=re.search(r'(\d+(?:\.\d+)?)\s*分(?:以上|及以上|起|的)',q)
        minvotes=re.search(r'(\d+)\s*人(?:以上|及以上)',q)
        is_rating=has('评分','口碑','评价','好看','推荐','值得买','喜欢','手感','性价比','高分','低分','最受欢迎','人气最高','人气排行') or bool(minscore)
        is_price=has('折扣','打折','多少钱','点券','价格','售价','最低价','原价','秒杀','优惠','返场','便宜','预算')
        # Use category matching against table metadata, not guesses about visual style.
        tags=sorted({r.get('tag') for r in rows if r.get('tag')},key=len,reverse=True)
        series=sorted({x for r in rows for x in (r.get('series') or '').split('/') if x},key=len,reverse=True)
        collabs=sorted({r.get('collab') for r in rows if r.get('collab')},key=len,reverse=True)
        tag=next((x for x in tags if x in q and x not in ('荣耀典藏','无双限定')), '')
        ser=next((x for x in series if x in q),''); collab=next((x for x in collabs if x in q),'')
        if not collab:
            collab=next((x for x in ('三丽鸥','西游记','狐妖小红娘','圣斗士','柯南','哪吒','敦煌','诡秘之主') if x in q),'')
        for synonym,target in [('机甲','机甲皮肤'),('二次元','二次元皮肤'),('校园','校园皮肤'),('音乐','音乐皮肤'),('海滩','海滩皮肤'),('六元','6元皮'),('6元','6元皮')]:
            if synonym in q and not ser: ser=target
        role=next((x for x in ('射手','法师','坦克','战士','刺客','辅助') if x in q),'')
        listing=has('哪些','所有','全部','排行','排名','最高','最低','推荐','几款','多少款','一共','最多','最少','最新','最近','最早','前十','top','Top') or not ss
        # For a named skin, attribute words are question intents, not contradictory filters.
        if listing and not (ss and len(ss)==1):
            limitflag='否' if has('非限定','不限','不是限定') else '是' if '限定' in q and not tag and not ser else ''
            selected=filter_rows(selected,quality=quality or '',year=year[1] if year and not has('评分时间','评分日期','年评分') and not is_price else '',limited=limitflag,role=role,tag=tag,series=ser,collab=collab or ('全部联动' if has('联动皮肤','联名皮肤') else ''),cp=has('情侣皮肤','CP皮','cp皮'),min_score=float(minscore[1]) if minscore else 0,min_votes=int(minvotes[1]) if minvotes else 0,rating_year=year[1] if year and has('评分时间','评分日期','年评分') else '')
        if not selected: st.info('没有符合这些筛选条件的已收录皮肤。'); return
        if has('免费','白嫖','碎片兑换','碎片商店','多少碎片','皮肤碎片','福利礼册','皮肤活动','获取活动','怎么获得','如何获得','怎么获取'):
            items=select_related(events,selected)
            if has('免费','白嫖'):items=[e for e in items if '免费' in e['kind']]
            if has('碎片'):items=[e for e in items if '碎片' in e['kind']]
            if has('福利礼册'):items=[e for e in items if '礼册' in e['text']]
            if has('现在','当前','正在','今天','本周'):items=[e for e in items if event_status(e)=='公告有效期内' or (not e.get('end') and e['start']<=today)]
            if has('即将','未来','还没上线','明天'):items=[e for e in items if e['start']>today]
            if items or not ss or has('免费','白嫖','碎片','礼册','活动'):
                show_events(items); return
        if has('年度评选','顶级皮肤','最佳无双','最佳典藏','最佳珍品','票选','投票结果','第一档','淘汰档'):
            items=[r for r in select_related(reviews,selected) if r['kind']=='2026顶级皮肤社区票选']
            if quality: items=[r for r in items if quality in r.get('grade','')]
            if has('第一档','最好','最高','最佳','第一名'):items=[r for r in items if r.get('tier') in ('第一档','第1名')]
            if has('淘汰档'):items=[r for r in items if r.get('tier')=='淘汰档']
            show_reviews(items,'票选');return
        if has('手感'):
            items=[r for r in select_related(reviews,selected) if '手感评分' in r['kind']]
            if items: show_reviews(items,'手感');return
            st.info('暂无该范围的独立手感评分；以下只检索已有评价摘要，不以综合分替代手感。')
            review_search(q,select_related(reviews,selected));return
        if has('视频','动图','技能特效展示','特效演示'):
            show([r for r in selected if r.get('video_id') or r.get('gif')]);return
        if is_price:
            items=select_related(ds,selected)
            if year: items=[d for d in items if year[1] in d.get('period','')]
            if has('返场'): items=[d for d in items if '返场' in d.get('event','')]
            cap=re.search(r'(\d+)\s*点券(?:以内|以下|之内|预算)',q) or re.search(r'预算(?:为|是)?\s*(\d+)\s*点券',q)
            if cap: items=[d for d in items if d['sale']<=int(cap[1])]
            elif re.search(r'(\d+)\s*点券',q):
                amount=int(re.search(r'(\d+)\s*点券',q)[1]);items=[d for d in items if d['sale']==amount]
            active_only=has('现在','当前','今天','目前','本周','正在')
            if active_only:items=[d for d in items if active(d,today)]
            prices(items,only_active=active_only)
            if has('性价比','值得买','推荐','评分','口碑'):
                allowed={key(d) for d in items}; evaluations([r for r in selected if key(r) in allowed])
            return
        if (has('对比','比较','区别') or len(ss)>1) and (len(ss)>1 or len(hs)>1):
            show(selected); prices(select_related(ds,selected)); return
        if not ss and not (ser or tag or collab) and has('风格','风的皮肤','类型的皮肤','科幻','仙侠','古风','可爱','科技感','暗黑','梦幻') and has('推荐','找','喜欢','有没有','想要','哪些'):
            semantic_recommend(q,selected); return
        if is_rating:
            if has('手感','特效'):
                st.info('综合评分不等于手感或特效专门评分；可参考已有个人评述，不能据此断言哪款手感最佳。')
            if has('最新评分','最近评分'):
                show(sorted([r for r in selected if r.get('community')],key=lambda r:r['community']['rating_date'],reverse=True)); return
            if has('评分人数最多','投票人数最多','人气最高','人气排行'):
                st.caption('按评分人数区间下限排序；同一区间无法比较实际人数。'); show(sorted([r for r in selected if r.get('community')],key=lambda r:sample_min(r['community']['sample']),reverse=True)); return
            if has('最低分','评分最低','低分'):
                show(rank_scores(selected,ascending=True)); return
            evaluations(selected); return
        if has('最新','最近上线','最晚','最早'):
            show(sorted([r for r in selected if r.get('date') and r['date']<=today],key=lambda r:r['date'],reverse=not has('最早'))[:20]); return
        if not hs and not ss and has('最多','最少','排名','排行') and not any((quality,tag,ser,collab,role,year)):
            ranking=Counter(r['hero'] for r in selected if '（旧版）' not in r['skin']); st.dataframe([{'英雄':h,'收录皮肤数':n} for h,n in sorted(ranking.items(),key=lambda x:x[1],reverse=not has('最少'))],hide_index=True); return
        if has('多少款','多少皮肤','几个皮肤','几款','总数','数量','总共','一共有','一共多少') and not ss:
            st.write(f'符合条件的知识库记录共 {len(selected)} 条。含少量历史版本，非游戏实时总数。'); return
        if not ss and (quality or tag or ser or collab or role or year or has('限定','CP皮','cp皮','情侣皮肤','联动皮肤','皮肤大全')):
            show(selected); return
        if not hs and not ss:
            st.info('请指定英雄、皮肤名称或筛选条件；本系统不回答知识库外的任意问题。'); return
        # Basic natural-language QA remains BERT-ranked; explicit unsupported fields don't fall through to an unrelated answer.
        typ,sim,standard=infer(q,selected,bool(ss)); st.caption(f'BERT 匹配：{standard} · 相似度 {sim:.4f}（非正确率）')
        if sim<.48: st.info('相关性偏低，无法可靠回答，请换一种表达。'); return
        if ss:
            explicit={'quality':('品质','级别','什么档次'),'date':('上线','什么时候出','哪年出'),'obtain':('怎么获得','怎么获取','如何获得'),'limited':('限定',),'series':('系列','主题'),'collab':('联动','联名'),'cp':('CP','cp','情侣'),'owner':('谁的','哪个英雄','属于谁')}
            for k,words in explicit.items():
                if has(*words):typ=k;break
            for r in selected:
                if typ=='owner':st.write(f"{r['skin']}属于{r['hero']}。")
                elif typ=='cp':st.write(f"{r['skin']}："+('社区表标记为CP皮肤' if r.get('cp') else '社区表未标记为CP皮肤（可能未收录）'))
                elif typ in ('quality','date','obtain','limited','series','collab','description'):st.write(f"{r['skin']}：{r.get(typ) or '该属性暂无可靠资料。'}")
                elif typ=='score': evaluations([r]); return
                elif typ=='profile':st.write(r.get('description') or '暂无官方简介。')
            gallery(selected); return
        if typ=='count': st.write(f'当前收录 {len(selected)} 条记录（含可能的旧版本）。'); return
        show(selected)
    # Natural-language query planner: BERT semantic intent + explicit factual constraints.
    from core.nl_query import PROTOTYPES, alias, constraints, date_matches, score_matches, top_n, followup
    @st.cache_resource(show_spinner=False)
    def intent_index(_model):
        specs=[(k,s) for k,ss in PROTOTYPES.items() for s in ss]
        return specs,_model.encode([s for k,s in specs],normalize_embeddings=True)
    specs,proto=intent_index(model)
    def smart_answer(q):
        if account_market.account_gate(q):
            account_ui.answer(st,q,rows,model,account_index);return
        original=q
        q=alias(q,byhero)
        def entities(text):
            sn=match_names(text,{r['skin'] for r in rows})
            sn=[n for n in sn if n not in byhero or has_skin_phrase(text,n)]
            masked=normalize(text)
            for n in sn:masked=masked.replace(normalize(n),' ')
            return match_names(masked,byhero),sn
        hs,ss=entities(q)
        q,continued=followup(q,st.session_state.get('v6_context'),bool(hs or ss))
        if continued:
            hs,ss=entities(q);st.caption('沿用上一轮查询对象：'+q)
        if hs or ss:
            st.session_state['v6_context']={'scope':'、'.join(hs+ss)}
        elif not continued:
            st.session_state.pop('v6_context',None)
        has=lambda *w:any(x in q for x in w)
        c=constraints(q,today); n=top_n(q)
        # Remove recognized entities before classifying intent; numbers are parsed separately.
        text=q
        for s in sorted(hs+ss,key=len,reverse=True):text=text.replace(s,'这款皮肤' if s in ss else '这个英雄')
        sem=proto@model.encode(text,normalize_embeddings=True)
        best=int(sem.argmax()); intent=specs[best][0]
        st.caption(f'BERT 意图参考：{specs[best][1]} · {float(sem[best]):.3f}（相似度非正确率）')
        if has('铭文','出装','怎么连招','如何上分','技能伤害') and not has('皮肤','特效'):
            st.info('本系统仅收录皮肤相关资料。');return
        # Preserve explicit pairs in cross-hero comparisons, and resolve same-name skins by hero.
        selected=[r for r in rows if (not hs or r['hero'] in hs) and (not ss or r['skin'] in ss)]
        if (hs or ss) and not selected:
            st.warning('未找到匹配的英雄与皮肤组合，请核对名称。');return
        if ss and not hs and len({r['hero'] for r in selected})>1:st.caption('该名称涉及多位英雄，保留所有对应记录。')
        is_price=has('点券','预算','售价','价格','原价','多少钱','折扣','优惠','打折','最低价','秒杀','返场','便宜','花费','花多少钱') or 'budget' in c or (intent=='price' and bool(hs or ss))
        is_event=has('免费','白嫖','碎片','礼册','怎么获得','怎么获取','获取途径','怎么拿','如何获得','怎么领取','怎么解锁','获取方式','领皮肤','送皮肤') or (intent=='obtain' and bool(hs or ss))
        is_rating=has('评分','口碑','评价','值得','好看','人气','受欢迎','喜欢','高分','低分','分数','打分','推荐','性价比') or (intent in ('rank','score') and bool(hs or ss or has('皮肤','外观','推荐'))) or 'score_lo' in c or 'score_hi' in c
        date_rating=has('评分日期','评分时间','最近评分','最新评分','更新评分','评分更新','年评分','评分记录')
        qs=[x for x in ('珍品无双','珍品传说','荣耀典藏','典藏','无双','传说','史诗','勇者') if x in q]
        qualities=[]
        for x in qs:
            if any(x in y for y in qualities):continue
            qualities.append(x)
        qualities=['典藏' if x=='荣耀典藏' else x for x in qualities]
        role=next((x for x in ('射手','法师','坦克','战士','刺客','辅助') if x in q),'')
        # For a named skin, words like 传说 are usually asked attributes, not filters.
        if not ss:
            if qualities:selected=[r for r in selected if quality_group(r.get('quality','')) in qualities]
            if role:selected=[r for r in selected if r.get('role')==role]
            if has('非限定','不限时','常驻','不限定'):selected=[r for r in selected if r.get('limited')=='否']
            elif '限定' in q and not has('限定状态','限定吗','限时活动'):selected=[r for r in selected if r.get('limited')=='是']
            if has('CP皮','cp皮','情侣皮肤','情侣款'):selected=[r for r in selected if r.get('cp')]
            if has('联动皮肤','联名皮肤') and not any(r.get('collab') and r['collab'] in q for r in rows):selected=[r for r in selected if r.get('collab')]
            for f in ('tag','series','collab'):
                opts=sorted({v for r in rows for v in str(r.get(f) or '').split('/') if v and len(v)>1 and v not in ('荣耀典藏','无双限定')},key=len,reverse=True)
                val=next((x for x in opts if x in q),'')
                if not val and f=='series':val=next((v for x,v in [('机甲','机甲皮肤'),('二次元','二次元皮肤'),('校园','校园皮肤'),('海滩','海滩皮肤')] if x in q),'')
                if not val and f=='collab':val=next((x for x in ('三丽鸥','狐妖小红娘','圣斗士','柯南','西游记','诡秘之主') if x in q),'')
                if val:selected=[r for r in selected if val in str(r.get(f) or '')]
        if not (is_price or is_event) or has('上线','推出','出的','发布') or date_rating:
            selected=[r for r in selected if date_matches(r.get('community',{}).get('rating_date','') if date_rating else r.get('date',''),c)]
        selected=[r for r in selected if score_matches(r.get('community',{}).get('score'),c) and (not c.get('votes') or sample_min(r.get('community',{}).get('sample',''))>=c['votes'])]
        if not selected:st.info('没有符合这些条件的已收录记录；缺失字段不会被当作零或否。');return
        limit=n or 12
        counting=has('多少款','多少个皮肤','多少个外观','多少皮肤','多少种皮肤','几款','几个皮肤','几种皮肤','数量','总数','总共','一共多少','有几个','有几种') and not has('推荐','前几','前十') or intent=='count' and not is_price and not ss and not has('最多','最少','排行','排名')
        if is_event:
            items=select_related(events,selected)
            if has('免费','白嫖','不花钱','零氪'):items=[e for e in items if '免费' in e['kind']]
            if has('碎片'):items=[e for e in items if '碎片' in e['kind']]
            if has('现在','目前','今天','正在','当前','本周'):items=[e for e in items if event_status(e)=='公告有效期内']
            if has('即将','未来','明天','还没开始','接下来'):items=[e for e in items if e['start']>today and (not has('明天') or e['start']==(datetime.fromisoformat(today)+timedelta(days=1)).date().isoformat())]
            items=[e for e in items if date_matches(e['start'],c)]
            if items or not ss or has('免费','白嫖','碎片','活动','礼册'):
                if counting:st.write(f'符合条件的获取活动共 {len(items)} 条，涉及 {len({key(e) for e in items})} 款皮肤。')
                show_events(items);return
            for r in selected:st.write(f"{r['hero']}·{r['skin']}：{r.get('obtain') or '图鉴未收录获取方式。'}")
            st.caption('图鉴获取方式不代表当前一定可购买。');gallery(selected,limit);return
        if is_price:
            items=select_related(ds,selected)
            if any(k in c for k in ('year_lo','year_hi','date_lo','date_hi')) and not has('上线','推出','出的'):
                items=[d for d in items if date_matches(d.get('start') or (re.search(r'20\d{2}-\d{2}-\d{2}',d.get('period','')) or [''])[0],c)]
            if has('现在','目前','今天','正在','当前','本周'):items=[d for d in items if active(d,today)]
            if has('未来','即将','接下来','明天'):items=[d for d in items if d.get('start','')>today]
            if has('返场'):items=[d for d in items if '返场' in d.get('event','')]
            if 'budget' in c:
                if c.get('yuan'):st.caption('人民币预算按常规10点券≈1元估算，不含充值优惠。')
                items=[d for d in items if d['sale']<=c['budget']]
            else:
                amount=re.search(r'(\d+)\s*点券',q)
                if amount:items=[d for d in items if d['sale']==int(amount[1])]
            if has('最低','最便宜','最划算','最省') or n:
                items=sorted(items,key=lambda d:d['sale']);st.caption('按已收录活动价排序，不代表实际历史全网最低价。')
                if n:items=items[:n]
            if counting:st.write(f'符合条件的价格公告 {len(items)} 条，涉及 {len({key(d) for d in items})} 款皮肤。')
            prices(items)
            if is_rating:
                keys={key(d) for d in items};show(rank_scores([r for r in selected if key(r) in keys])[:limit],limit)
            return
        if has('手感','打击感','操作反馈','操作轻盈','音效','评测正文','评论怎么说','玩家怎么说'):
            items=select_related(reviews,selected)
            if has('手感','打击感','操作反馈'):
                hand=[r for r in items if '手感评分' in r['kind']];
                if hand:show_reviews(sorted(hand,key=lambda r:r.get('score',0),reverse=True)[:limit],'手感');return
            review_search(q,items);return
        if has('文章','评测帖','攻略帖','帖子','评述','评测链接'):
            ids=list(range(len(articles)))
            if hs or ss:ids=[i for i in ids if any(x in articles[i]['title'] for x in hs+ss)]
            if not ids:st.info('没有对应文章标题索引，不代表没有相关帖子。');return
            sims=amat@model.encode(q,normalize_embeddings=True)
            for i in sorted(ids,key=lambda i:float(sims[i]),reverse=True)[:limit]:
                a=articles[i];st.markdown(f"[{a['title']}]({a['source']}) · {a['date']}")
            st.caption('只有文章标题索引，并未抓取全文。');return
        if has('年度评选','顶级皮肤','票选','淘汰档','第一档'):answer(q);return
        if has('视频','动图','技能特效展示','特效演示','实战演示'):
            show([r for r in selected if r.get('video_id') or r.get('gif')],limit);return
        if has('对比','比较','有什么区别','哪个好','哪一个更','哪款更') and (len(ss)>1 or len(hs)>1):
            st.write('以下并列展示已收录属性；缺失字段不参与优劣判断。');show(selected,limit)
            if is_rating: evaluations(selected)
            if select_related(ds,selected):prices(select_related(ds,selected))
            return
        if has('平均分','平均评分','平均得分','均分','平均口碑'):
            rated=[r for r in selected if r.get('community')];
            if not rated:st.info('暂无评分资料。');return
            st.write(f'已收录 {len(rated)} 款有评分的皮肤，简单平均分为 {sum(r["community"]["score"] for r in rated)/len(rated):.2f}/10。未按评分人数加权。')
            if has('每个英雄','各英雄','英雄排名','哪个英雄'):
                grouped=defaultdict(list)
                for r in rated:grouped[r['hero']].append(r['community']['score'])
                st.dataframe(sorted([{'英雄':h,'评分皮肤数量':len(v),'平均分':round(sum(v)/len(v),2)} for h,v in grouped.items()],key=lambda x:x['平均分'],reverse=True)[:n or 100],hide_index=True)
            return
        if counting and not ss:
            st.write(f'符合条件的知识库记录共 {len(selected)} 条（含少量旧版本，不代表游戏实时总数）。');
            if has('分别','各个','各英雄','每个英雄','分布','按英雄'):
                st.dataframe([{'英雄':k,'记录数':v} for k,v in Counter(r['hero'] for r in selected).most_common()],hide_index=True)
            return
        if has('最多','最少','皮肤数量排名') and not hs and not ss and not has('评分人数','投票人数','人气','分数','评分','高分','低分'):
            ranking=sorted(Counter(r['hero'] for r in selected if '（旧版）' not in r['skin']).items(),key=lambda p:p[1],reverse=not has('最少'))
            st.dataframe([{'英雄':h,'收录皮肤数':v} for h,v in ranking[:n or 100]],hide_index=True);return
        if has('最新','最近上线','最早','最晚','刚出','最近出的','新出的','新皮肤','最老','年代最久') and not date_rating and not has('评分最高','口碑最好'):
            future=has('即将','未来','还没上线','未上线')
            items=sorted([r for r in selected if r.get('date') and (r['date']>today if future else r['date']<=today)],key=lambda r:r['date'],reverse=not has('最早','最老','年代最久'))
            show(items[:n or 20],limit);return
        if has('即将上线','还没上线','未来上线'):
            show(sorted([r for r in selected if r.get('date','')>today],key=lambda r:r['date']),limit);return
        # BERT style search for open-ended preferences rather than inventing recommendations.
        if not ss and (has('古风','仙侠','科幻','科技感','可爱','暗黑','梦幻','中国风','国风','童话','清新','华丽','机械风','水墨','帅气','风格','风的皮肤','主题风') or intent=='style') and has('推荐','想','喜欢','找','有没有','哪些','有无'):
            semantic_recommend(q,selected);return
        if is_rating and not (ss and has('什么品质','什么级别','什么时候','怎么获得')):
            if date_rating:items=sorted([r for r in selected if r.get('community')],key=lambda r:r['community']['rating_date'],reverse=True)
            elif has('评分人数最多','投票人数最多','人气最高','人气排行','参与人数'):
                st.caption('按原表评分人数区间下限排序，区间内顺序不可精确比较。');items=sorted([r for r in selected if r.get('community')],key=lambda r:sample_min(r['community']['sample']),reverse=True)
            else:items=rank_scores(selected,ascending=has('最低分','评分最低','最差','低分','最不受欢迎'))
            if has('好看','值得买','喜欢','性价比'):st.caption('以社区综合评分辅助推荐，不代表客观审美、实时价格或专项手感。')
            if n:show(items[:n],limit)
            else:evaluations(selected)
            return
        if ss:
            # Multi-attribute questions can return several facts at once.
            attrs=[]
            for f,label,words in [('owner','所属英雄',('谁的','哪个英雄','属于谁')),('quality','品质',('品质','级别','档次','规格')),('date','上线日期',('上线','什么时候','哪年','哪天','多久','哪一年')),('limited','限定',('限定','常驻')),('series','系列',('系列','主题')),('collab','联动',('联动','联名','IP')),('description','简介',('故事','背景','特色','设计','介绍')),('obtain','获取方式',('获得','获取','购买方式'))]:
                if has(*words):attrs.append((f,label))
            if not attrs and intent in ('owner','quality','date','description','limited','series','collab','obtain'):attrs=[(intent,{'owner':'所属英雄','quality':'品质','date':'上线日期','description':'简介','limited':'限定','series':'系列','collab':'联动','obtain':'获取方式'}[intent])]
            if attrs:
                for r in selected:
                    st.markdown(f"**{r['hero']} · {r['skin']}**")
                    for f,label in attrs:
                        st.write(f"{label}：{(r['hero'] if f=='owner' else r.get(f)) or '暂未收录可靠资料'}")
                    if is_rating:
                        cc=r.get('community',{});st.write(f"社区评分：{cc.get('score','未收录')}；评分日期：{cc.get('rating_date','未知')}")
                gallery(selected,limit);return
            if has('图片','原画','长什么样','看看','长啥样','什么样子','展示') or intent in ('image','profile'):show(selected,limit);return
        if not ss and (hs or qualities or role or c or has('皮肤','联动','限定','情侣','CP')) and not (intent=='unsupported' and not hs):
            if hs or qualities or role or c or has('哪些','全部','所有','图鉴','联动','限定','情侣','CP'):show(selected[:n] if n else selected,limit);return
        answer(q)

    tabs=st.tabs(['智能问答','皮肤图鉴与筛选','社区排行榜','价格与活动','评述文章','数据说明','获取活动与专项评价','账号价值分析'])
    with tabs[0]:
        st.caption('例如：公孙离评分最高的皮肤 / 2026年传说皮肤 / 9分以上的机甲皮肤 / 哪些皮肤现在打折')
        with st.form('question'):
            q=st.text_input('请输入自然语言问题'); submit=st.form_submit_button('查询',type='primary')
        if submit and q.strip():st.session_state['v6_q']=q.strip()
        if st.button('清空问答上下文'):
            st.session_state.pop('v6_context',None);st.session_state.pop('v6_q',None)
        if st.session_state.get('v6_q'):smart_answer(st.session_state['v6_q'])
    with tabs[1]:
        cols=st.columns(4)
        h=cols[0].selectbox('英雄',['全部']+sorted(byhero)); qual=cols[1].selectbox('品质',['全部']+sorted({quality_group(r.get('quality','')) for r in rows if r.get('quality')})); yr=cols[2].selectbox('上线年份',['全部']+sorted({r['date'][:4] for r in rows if r.get('date')},reverse=True)); lm=cols[3].selectbox('限定',['全部','是','否'])
        cols=st.columns(4); role=cols[0].selectbox('职业',['全部']+sorted({r['role'] for r in rows if r.get('role')})); ser=cols[1].selectbox('皮肤系列',['全部']+sorted({x for r in rows for x in (r.get('series') or '').split('/') if x})); tg=cols[2].selectbox('皮肤标签',['全部']+sorted({r['tag'] for r in rows if r.get('tag')})); co=cols[3].selectbox('联动对象',['全部','全部联动']+sorted({r['collab'] for r in rows if r.get('collab')}))
        cp=st.checkbox('仅CP皮肤'); ms=st.slider('最低社区评分（0表示不过滤）',0.,10.,0.,.1); text=st.text_input('名称关键词',key='catalog_search'); null=lambda x:'' if x=='全部' else x
        items=filter_rows(rows,hero=null(h),quality=null(qual),year=null(yr),limited=null(lm),role=null(role),tag=null(tg),series=null(ser),collab=null(co),cp=cp,min_score=ms)
        if text:items=[r for r in items if normalize(text) in normalize(r['hero']+r['skin'])]
        show(items)
        with st.expander('BERT 风格语义搜索'):
            pref=st.text_input('描述想要的皮肤风格，如 科幻机甲、梦幻童话、东方神话')
            if pref.strip():semantic_recommend(pref.strip(),items)
    with tabs[2]:
        st.caption('同一评分表内排名。不同皮肤的评分日期可能相差数年，不能视为实时结果。')
        a,b,c,d=st.columns(4); hh=a.selectbox('英雄范围',['全部']+sorted(byhero),key='rankhero'); qq=b.selectbox('品质范围',['全部']+sorted({quality_group(r.get('quality','')) for r in scored if r.get('quality')}),key='rankquality'); yy=c.selectbox('评分年份',['全部']+sorted({r['community']['rating_date'][:4] for r in scored},reverse=True)); votes=d.selectbox('评分人数区间下限',[0,500,1000,2000,3000,5000,10000]); order=st.radio('排序',['评分从高到低','评分从低到高','评分日期从新到旧'],horizontal=True)
        items=filter_rows(scored,hero=null(hh),quality=null(qq),rating_year=null(yy),min_votes=votes)
        show(sorted(items,key=lambda r:r['community']['rating_date'],reverse=True) if order=='评分日期从新到旧' else rank_scores(items,order=='评分从低到高'))
    with tabs[3]:
        a,b,c=st.columns(3); hh=a.selectbox('活动英雄',['全部']+sorted({d['hero'] for d in ds})); only=b.checkbox('仅公告有效期内'); cap=c.number_input('最高点券预算（0不限）',min_value=0,value=0,step=60)
        prices([d for d in ds if hh=='全部' or d['hero']==hh],only,cap or None)
    with tabs[4]:
        st.caption('索引来自评分表中的皮肤评述帖汇总，未抓取正文，不能作为已读文章内容回答。')
        cat=st.selectbox('文章分类',['全部']+sorted({a['category'] for a in articles if a['category']})); t=st.text_input('文章标题关键词'); found=[a for a in articles if (cat=='全部' or a['category']==cat) and t in a['title']]; st.write(f'共 {len(found)} 篇')
        semantic=st.text_input('按主题语义找评述文章（BERT）',key='article_semantic')
        if semantic.strip() and amat is not None:
            scores=amat@model.encode(semantic,normalize_embeddings=True); ids={id(a):i for i,a in enumerate(articles)}
            found=sorted(found,key=lambda a:float(scores[ids[id(a)]]),reverse=True)
        else:found=sorted(found,key=lambda a:a['date'],reverse=True)
        for a in found[:60]: st.markdown(f"[{a['title']}]({a['source']}) · {a['date']} · {a['category']} · 浏览量 {a['views']}")
    with tabs[5]:
        st.markdown(f'**官方图鉴**：[原始接口]({OFFICIAL})；旧英雄表补充名称。**社区评分**：[腾讯文档原表]({COMMUNITY})；以单条评分时间为准。')
        st.dataframe([{'字段':'图片','覆盖':sum(bool(r.get('image')) for r in rows)},{'字段':'上线日期','覆盖':sum(bool(r.get('date')) for r in rows)},{'字段':'品质','覆盖':sum(bool(r.get('quality')) for r in rows)},{'字段':'评分','覆盖':len(scored)},{'字段':'限定状态','覆盖':sum(bool(r.get('limited')) for r in rows)},{'字段':'系列','覆盖':sum(bool(r.get('series')) for r in rows)}],hide_index=True)
        st.caption('官方属性优先，缺失属性由社区表补充；社区评分为用户满意度，不是专业评测。旧版皮肤记录独立保留。当前活动非实时商城查询。')

    with tabs[6]:
        st.subheader('获取活动与专项评价')
        kind=st.selectbox('资料类型',['获取活动','手感独立评分','2026顶级皮肤票选','年限皮肤独立评分','BERT评价摘要搜索'])
        hero=st.selectbox('限定英雄',['全部']+sorted(byhero),key='v6_hero')
        term=st.text_input('皮肤关键词',key='v6_term')
        sel=[r for r in rows if (hero=='全部' or r['hero']==hero) and (not term or normalize(term) in normalize(r['skin']))]
        if kind=='获取活动':
            status=st.selectbox('时间状态',['全部','尚未开始（公告计划）','公告有效期内','已结束','公告记载长期/未注明截止，当前状态未核实'])
            show_events([e for e in select_related(events,sel) if status=='全部' or event_status(e)==status])
        elif kind=='BERT评价摘要搜索':
            query=st.text_input('描述想了解的口碑，例如：操作轻盈、特效华丽')
            if query:review_search(query,select_related(reviews,sel))
        else:
            k={'手感独立评分':'虎扑手感评分','2026顶级皮肤票选':'2026顶级皮肤社区票选','年限皮肤独立评分':'虎扑年限皮肤独立评分'}[kind]
            show_reviews([r for r in select_related(reviews,sel) if r['kind']==k], '手感' if kind=='手感独立评分' else kind)

    with tabs[7]:
        account_ui.page(st,rows,model,account_index)

if __name__=='__main__':main()
