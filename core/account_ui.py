"""Streamlit views for the six account analysis capabilities."""
from core import account_market as m
from core.knowledge import DATA
import json, statistics

def table(st,rows):
    st.dataframe([{'编号':r.get('id',''), '区服':r['server'], **{v:r.get(k) for k,v in m.FIELDS.items()},'挂牌价(元)':r['price'],'平台':r['platform'],'挂牌日期':r.get('listed_date') or '未知','检索/观察日期':r['observed_date'],'缓存时效':r.get('snapshot_age','原始记录'),'段位':r.get('rank'),'来源定位':r.get('source_locator'),'来源':r['source'],'已知皮肤(非完整清单)':'、'.join(r.get('named_skins',[]))} for r in rows],hide_index=True,use_container_width=True)

def show_estimate(st,f,rows):
    st.write('提取配置：'+ '；'.join(f'{m.FIELDS.get(k,k)}：{v}' for k,v in f.items()))
    a=m.estimate(f,rows)
    if 'median' in a:
        st.metric('参考挂牌中位数',f"¥{a['median']:,.0f}");st.write(f"参考样本范围 ¥{a['low']:,.0f}–¥{a['high']:,.0f}；{len(a['neighbors'])} 条近邻。")
    st.info(a['reason'])
    if a['neighbors']:table(st,[r for _,r in a['neighbors']])
    return a

def answer(st,q,catalog,model,index,force=None):
    rows=m.load_market();intent,sim=m.route(q,model,index);intent=force or intent
    st.caption(m.NOTICE)
    if any(w in q for w in ('怎么交易','如何交易','怎么卖号','怎么买号','找回怎么办','如何找回','过户教程','登录账号','改实名')):
        st.info('本模块只提供公开挂牌研究及收藏属性分析，不提供实际交易操作。');return
    st.caption(f'行情知识库 {len(rows)} 条挂牌快照；检索/观察时间 {min(r["observed_date"] for r in rows)} 至 {max(r["observed_date"] for r in rows)}。非实时。')
    if not intent:st.info('未识别为明确的账号查询，请说明估价、行情、预算、对比、价值或稀缺性。');return
    st.caption('查询意图：'+m.LABELS[intent]+(f'（BERT相似度 {sim:.3f}）' if sim is not None else '（明确条件路由）'))
    if sim is None and model is not None and index is not None:
        labels,mat=index; scores=mat@model.encode(q,normalize_embeddings=True); i=int(scores.argmax()); st.caption(f'BERT 意图参考：{m.LABELS[labels[i]]} · {float(scores[i]):.3f}（规则优先，不代表准确率）')
    f=m.features(q);hits=m.named_catalog(q,catalog);names=sorted({r['skin'] for r in hits})
    if intent=='estimate':show_estimate(st,f,m.named_market(rows,names) if names else rows)
    elif intent=='compare':
        parts=m.comparison_parts(q)
        if len(parts)!=2:st.info('请按 A号：V8、300皮肤、2典藏；B号：V7、350皮肤、1典藏 的格式输入。');return
        estimates=[]
        for col,label,p in zip(st.columns(2),('A号','B号'),parts):
            with col:
                st.subheader(label);ff=m.features(p);estimates.append(show_estimate(st,ff,rows))
                price=m.budget(p)
                if price and 'median' in estimates[-1]:st.write(f"输入价格 ¥{price}；相对样本中位数差额 ¥{price-estimates[-1]['median']:+,.0f}。")
        if all('median' in a for a in estimates):st.write('两组近邻挂牌中位数差额（A−B）：¥'+f"{estimates[0]['median']-estimates[1]['median']:+,.0f}"+'；不能据此保证成交或安全性。')
    elif intent in ('market','budget'):
        cap=m.budget(q) if intent=='budget' else None
        if intent=='budget' and cap is None:st.info('请给出人民币预算，例如 800元以内。');return
        found=m.select_market(m.named_market(rows,names) if names else rows,f,cap,q)
        if not found:st.info('没有符合条件的已收录挂牌样本；缺失字段不视为0。');return
        ps=[r['price'] for r in found];st.write(f'符合条件 {len(found)} 条；挂牌均价 ¥{statistics.mean(ps):,.0f}，中位数 ¥{statistics.median(ps):,.0f}，范围 ¥{min(ps):,.0f}–¥{max(ps):,.0f}。')
        table(st,found)
    elif intent in ('value','rarity'):
        if hits:
            st.dataframe([{'英雄':r['hero'],'皮肤':r['skin'],'品质':r.get('quality','未知'),'限定':r.get('limited','未知'),'上线':r.get('date','未知'),'联动':r.get('collab',''),'系列':r.get('series',''),'社区评分':r.get('community',{}).get('score'),'已知挂牌提及次数':len(m.named_market(rows,[r['skin']]))} for r in hits],hide_index=True)
            st.caption('限定、品质、联动是收藏属性，不等于实际持有率或独立交易价格。挂牌提及次数受标题截断影响。')
            for r in hits[:6]:
                if r.get('image'):st.image(r['image'],caption=r['hero']+' · '+r['skin'],width=240)
        else:
            st.write('可分析的收藏属性：品质（荣耀典藏、无双、传说等）、限定状态、联动、系列、上线时间。贵族等级、皮肤总数、区服也属于比价特征。')
            if intent=='rarity':st.info('输入具体皮肤名称，例如 凤求凰、至尊宝、祈雪灵祝，才能分析已知属性。')
        if intent=='value':
            st.write('现有市场样本按明确记载的典藏数量分组（缺失不当作0）：')
            groups=[]
            for v in sorted({r['collector'] for r in rows if r.get('collector') is not None}):
                ps=[r['price'] for r in rows if r['collector']==v];groups.append({'典藏数量':v,'样本量':len(ps),'挂牌中位数(元)':statistics.median(ps)})
            st.dataframe(groups,hide_index=True);st.caption('不同组的皮肤总量、区服等可能不同；这是描述性统计，不是典藏的因果溢价或单皮肤价格。')

def page(st,catalog,model,index):
    st.subheader('账号价值分析 · 公开挂牌研究');st.caption(m.NOTICE)
    with st.form('account_question'):
        q=st.text_area('自然语言提问',placeholder='V8、300个皮肤、2个典藏的号能值多少钱？')
        mode=st.selectbox('查询方式',['自动识别']+list(m.LABELS.values()))
        submitted=st.form_submit_button('分析',type='primary')
    if submitted and q.strip():st.session_state['market_query']=(q,mode)
    if 'market_query' in st.session_state:
        q,mode=st.session_state['market_query'];answer(st,q,catalog,model,index,next((k for k,v in m.LABELS.items() if v==mode),None))
    history=DATA/'accounts_market_history.json'
    if history.exists():
        with st.expander('历史挂牌资料（不自动参与估价）'):
            historical=json.loads(history.read_text(encoding='utf-8'))
            st.caption(f'{len(historical)} 条较旧的检索缓存；实际挂牌日期未知，仅作为历史资料。')
            table(st,historical)
            st.download_button('下载历史挂牌 JSON',json.dumps(historical,ensure_ascii=False,indent=2),'accounts_market_history.json','application/json')
    with st.expander('挂牌数据（只读）'):
        rows=m.load_market();table(st,rows)
        st.download_button('下载挂牌知识库 JSON',json.dumps(rows,ensure_ascii=False,indent=2),'accounts_market.json','application/json')
        st.caption('公网版使用固定知识库，不接受访客上传或修改。')
