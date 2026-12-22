from html import escape
from collections import Counter
import json
from pathlib import Path
import numpy as np
import streamlit as st
from cold_search import Semantic, catalog, recommend

st.set_page_config(page_title="顾客个性化商品推荐", page_icon="🛍️", layout="wide")
st.markdown("""<style>.stApp{background:#f3f7f4;color:#173b31;font-family:Inter,"Microsoft YaHei",sans-serif}[data-testid="stHeader"]{background:rgba(243,247,244,.96)}.block-container{max-width:1180px;padding-top:2rem;padding-bottom:3rem}.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp label{color:#173b31}.stApp [data-testid="stCaptionContainer"] p{color:#607c71}.stApp [data-baseweb="tab-list"]{gap:6px;background:#fff;padding:6px;border:1px solid #dfeae4;border-radius:15px;box-shadow:0 5px 20px rgba(22,65,50,.05)}.stApp [data-baseweb="tab"]{border-radius:10px;padding:10px 18px;color:#41675b;font-weight:600}.stApp [data-baseweb="tab"][aria-selected="true"]{background:#174d3f;color:#fff}.stApp [data-baseweb="tab-highlight"]{display:none}.stApp [data-baseweb="tab-panel"]{padding:22px 2px}.stApp [data-testid="stButton"] button,.stApp [data-testid="stFormSubmitButton"] button{border-radius:10px;font-weight:600;min-height:42px}.stApp button[kind="primary"],.stApp [data-testid="stBaseButton-primary"]{background:#167355;color:#fff;border:0}.stApp button[kind="primary"]:hover,.stApp [data-testid="stBaseButton-primary"]:hover{background:#0d5841;color:#fff}.stApp [data-baseweb="input"],.stApp [data-baseweb="select"] > div,.stApp textarea{background:#fff;color:#173b31;border-radius:10px}.stApp input,.stApp textarea{color:#173b31}.stApp [data-testid="stExpander"]{border:1px solid #dce9e2;border-radius:14px;background:#fff}.stApp hr{border-color:#dce9e2}.hero{position:relative;overflow:hidden;background:linear-gradient(120deg,#123d32,#1b6c53);border-radius:22px;padding:32px 36px;margin-bottom:18px;box-shadow:0 16px 32px rgba(20,74,55,.16);color:#fff}.hero:after{content:"";position:absolute;width:220px;height:220px;right:-45px;top:-75px;border:38px solid rgba(255,255,255,.06);border-radius:50%}.hero .eyebrow{font-size:12px;letter-spacing:.15em;font-weight:700;color:#bce6cf}.hero h1{color:#fff!important;font-size:34px;line-height:1.2;margin:12px 0}.hero p{color:#d8eee3!important;margin:0;line-height:1.7}</style>""", unsafe_allow_html=True);BASE = Path(__file__).resolve().parent
HISTORY_LIMIT = 64
COLUMNS = ("神经网络", "个人常买", "全店热卖")

@st.cache_resource
def load():
    data = json.loads((BASE / "demo_inputs.json").read_text(encoding="utf-8"))
    cases = json.loads((BASE / "replay_cases.json").read_text(encoding="utf-8"))
    with np.load(BASE / "model.npz", allow_pickle=False) as file:
        model = {key: file[key] for key in file.files}
    return data, cases, model

def order_features(orders, code_to_id):
    counts = Counter()
    for order in orders:
        # The same product counts once per order, just as in the training notebook.
        counts.update(code_to_id[s] for s in sorted(set(order)) if s in code_to_id)
    return tuple(zip(*counts.most_common(HISTORY_LIMIT))) if counts else ((), ())

def rank(ids, counts, pop, w):
    if not ids:
        raise ValueError("没有训练目录内的历史商品")
    idx = np.asarray(ids, dtype=np.intp)
    counts = np.asarray(counts, dtype=np.float32)
    weight = np.log1p(counts)
    vec = (w["embedding_weight"][idx] * weight[:, None]).sum(axis=0) / weight.sum()
    hidden = np.maximum(w["mlp_0_weight"] @ vec + w["mlp_0_bias"], 0)
    neural = w["mlp_3_weight"] @ hidden + w["mlp_3_bias"]
    freq = .99 * pop / pop.max()
    freq[idx] += counts
    return {label: tuple(np.argsort(-scores, kind="stable")[:3].tolist())
            for label, scores in zip(COLUMNS, (neural, freq, pop))}

data, cases, w = load()
vocab = data["vocab"]
code_to_id = {sku: i for i, sku in enumerate(vocab)}
pop = np.asarray(data["popularity"], dtype=np.float32)
keywords = [
    ("PAPER CUP", "纸杯"), ("CAKE CASE", "蛋糕纸托 烘焙"),
    ("CAKE", "蛋糕 烘焙"), ("BAKING", "烘焙"), ("COOKIE CUTTER", "饼干模具 烘焙"),
    ("MOULD", "模具"), ("BUNTING", "彩旗 派对"), ("PARTY", "派对"),
    ("CANDLE", "蜡烛 家居"), ("MUG", "马克杯 家居"), ("NAPKIN", "餐巾纸"),
    ("BAG", "袋子"), ("LUNCH BOX", "便当盒"), ("JAR", "罐子"),
    ("BOTTLE", "瓶子"), ("HEART", "爱心"), ("CUP", "杯子"), ("CHRISTMAS", "圣诞"),
]

def name(i):
    return data["names"][i].strip() or "无商品名"

def item_label(sku):
    product = name(code_to_id[sku])
    hints = " ".join(dict.fromkeys(x for tag, word in keywords if tag in product.upper() for x in word.split()))
    return f"{hints} · {product} · {sku}" if hints else f"{product} · {sku}"

def show(preds, target=None):
    for col, label in zip(st.columns(3), COLUMNS):
        with col:
            st.markdown("#### " + label)
            for n, i in enumerate(preds[label], 1):
                mark = "  ✓ 命中" if target is not None and vocab[i] in target else ""
                st.markdown(f"<div class='card'><b>0{n}</b><br>{escape(name(i))}</div>", unsafe_allow_html=True)
                st.caption("商品编号：" + vocab[i] + mark)

st.markdown("""<style>.stApp [data-testid="stNumberInput"] [data-baseweb="input"],.stApp [data-testid="stNumberInput"] [data-baseweb="base-input"],.stApp [data-testid="stTextInput"] [data-baseweb="input"],.stApp [data-testid="stTextInput"] [data-baseweb="base-input"],.stApp [data-testid="stTextArea"] textarea{background:#fff!important;border-radius:10px!important}.stApp [data-testid="stNumberInput"] input,.stApp [data-testid="stTextInput"] input,.stApp [data-testid="stTextArea"] textarea{color:#173b31!important;background:transparent!important}.stApp [data-testid="stNumberInput"] button{background:#edf5f0!important;color:#173b31!important}.stApp [data-testid="stNumberInput"] button svg{fill:#173b31!important;color:#173b31!important}.stApp [data-baseweb="tag"]{background:#dcefe7!important;color:#173b31!important}.stApp [data-baseweb="tag"] *{color:#173b31!important}.stApp [data-testid="stCaptionContainer"] p{color:#536d62!important}</style>""", unsafe_allow_html=True)
st.markdown("""<style>.stApp input::placeholder{color:#687e75!important;opacity:1}.stApp [data-testid^="stBaseButton-primary"]{background:#187456!important;border-color:#187456!important;color:white!important}.stApp [data-testid^="stBaseButton-primary"] p{color:white!important}</style>""",unsafe_allow_html=True)
st.markdown("""<style>.stApp [aria-selected="true"] p,.stApp [data-testid="stBaseButton-primary"] p{color:white!important}.stApp [data-baseweb="select"] *{color:#173b31}.stApp [data-testid="stAlert"]{background:#eef7ef}.stApp [data-testid="stBaseButton-secondary"]{background:#fff;color:#173b31;border:1px solid #c7dcd1}.card{background:#fff;border:1px solid #dce9e2;border-radius:14px;padding:16px;margin:8px 0;color:#173b31;min-height:80px}.card b{color:#188062}</style><div class="hero"><div class="eyebrow">RECOMMENDATION STUDIO</div><h1>顾客个性化商品推荐</h1><p>从历史订单到下一件商品，探索三种推荐策略。</p></div>""", unsafe_allow_html=True)
st.markdown("""<style>.stApp [data-baseweb="input"],.stApp [data-baseweb="base-input"],.stApp [data-baseweb="select"] > div{background:#fff!important;color:#173b31!important;border-color:#c7dcd1!important}.stApp input,.stApp textarea{background:#fff!important;color:#173b31!important}.stApp input::placeholder,.stApp textarea::placeholder{color:#536d62!important;opacity:1!important}.stApp [data-baseweb="select"] svg{fill:#173b31!important}.stApp [role="tab"][aria-selected="true"],.stApp [role="tab"][aria-selected="true"] p{color:#fff!important}.stApp [role="tab"][aria-selected="true"]{background:#174d3f!important;border-radius:10px!important}.stApp [data-testid="stNumberInput"] input{background:#fff!important;color:#173b31!important}</style>""", unsafe_allow_html=True)
st.markdown("""<style>.stApp{background:#f7f6f1!important;color:#20352d!important}.stApp .hero{background:#f0f0e9!important;border-radius:0!important;border-top:4px solid #24463a!important;border-bottom:1px solid #ccd2c8!important;box-shadow:none!important;padding:30px 30px 28px!important}.stApp .hero:before,.stApp .hero:after{display:none!important}.stApp .hero .eyebrow{font-size:0!important;letter-spacing:0!important}.stApp .hero .eyebrow:after{content:'商品推荐 / 课程项目';font-size:12px;letter-spacing:.08em;color:#64766b;font-weight:600}.stApp .hero h1{color:#19392f!important;font-size:2.2rem!important;letter-spacing:-.02em!important;margin:12px 0!important}.stApp .hero p{color:#53675d!important}.stApp [role='tablist']{gap:4px;border-bottom:1px solid #cbd3ca!important}.stApp [role='tab']{padding:12px 18px!important;border-radius:0!important;color:#53675d!important}.stApp [role='tab'] p{color:#53675d!important}.stApp [role='tab'][aria-selected='true']{background:transparent!important;border-bottom:3px solid #24463a!important;color:#19392f!important}.stApp [role='tab'][aria-selected='true'] p{color:#19392f!important;font-weight:700!important}.stApp [data-testid='stButton'] button,.stApp [data-testid='stFormSubmitButton'] button{border-radius:4px!important;border:1px solid #24463a!important;background:#24463a!important;color:#fff!important;padding:.55rem 1.1rem!important}.stApp [data-testid='stButton'] button:hover,.stApp [data-testid='stFormSubmitButton'] button:hover{background:#315b4b!important;color:#fff!important}.stApp .card{background:#fff!important;border:1px solid #dce2da!important;border-radius:4px!important;box-shadow:none!important;padding:18px!important;min-height:90px!important}.stApp .card b{color:#957454!important}.stApp [data-testid='stCaptionContainer']{color:#65776c!important}.stApp [data-baseweb='select']>div,.stApp [data-baseweb='input']>div{border-radius:4px!important;border-color:#b8c5bb!important}</style>""", unsafe_allow_html=True)
st.markdown("""<style>.stApp [data-testid='stButton'] button p,.stApp [data-testid='stFormSubmitButton'] button p{color:#fff!important}.stApp [data-testid='stCaptionContainer'] p{color:#53675d!important}.stApp [data-testid='stTabs'] [role='tablist']{background:transparent!important;box-shadow:none!important;border:0!important;border-bottom:1px solid #cbd3ca!important;border-radius:0!important;padding:0!important}.stApp [data-testid='stTabs'] [role='tab']{border-radius:0!important}</style>""", unsafe_allow_html=True)
st.markdown("<style>.stApp [data-testid='stCaptionContainer']{opacity:1!important}.stApp small{color:#53675d!important;opacity:1!important}</style>", unsafe_allow_html=True)
st.markdown("""<style>.stApp [data-testid="stAlert"],.stApp [data-testid="stAlert"] div{background:#e7efe8!important;color:#203f32!important}.stApp [data-testid="stAlert"] p,.stApp [data-testid="stAlert"] span{color:#203f32!important}.stApp [data-testid="stAlert"] svg{color:#203f32!important;fill:#203f32!important}.stApp [data-baseweb="tag"]{background:#24463a!important;color:#fff!important}.stApp [data-baseweb="tag"] *{color:#fff!important;fill:#fff!important}.stApp [data-baseweb="tab-highlight"]{background-color:#24463a!important}</style>""",unsafe_allow_html=True)
st.markdown("""<style>.stApp [role="tab"]{color:#52665c!important}.stApp [role="tab"][aria-selected="true"]{color:#203f34!important}.stApp [role="tab"] *{color:inherit!important}.stApp .react-aria-SelectionIndicator{background-color:#24463a!important}.stApp .stMultiSelect .react-aria-ComboBox>[role="group"]{background:#fff!important;border:1px solid #b9c8bf!important;color:#294b3d!important}.stApp .stMultiSelect .react-aria-ComboBox>[role="group"]>button{color:#315348!important}.stApp .stMultiSelect [data-tag]{background:#24463a!important;color:#fff!important}.stApp .stMultiSelect [data-tag] *{color:#fff!important}</style>""", unsafe_allow_html=True)
st.write("根据顾客以前买过的商品，预测下一单。")
manual, cold, replay, examples = st.tabs(["自己录入订单", "一句话找商品", "真实订单回测", "快速试用"])

with manual:
    st.subheader("录入一个顾客的购买历史")
    st.caption(f"按从早到晚填写至少两张订单。可搜英文商品名、商品编号或常见中文关键词。目录有 {len(vocab):,} 种商品。只填商品，不用填姓名或联系方式。")
    st.number_input("订单张数", min_value=2, max_value=10, value=2, step=1, key="n_orders")
    orders = []
    for i in range(int(st.session_state.n_orders)):
        items = st.multiselect(f"订单 {i+1} 的商品", vocab, format_func=item_label,
                               placeholder="例如：蛋糕、彩旗、杯子，或输入编号", key=f"manual_{i}")
        orders.append(items)
    snapshot = tuple(tuple(sorted(order)) for order in orders)
    if st.button("生成我的推荐", type="primary", key="manual_predict"):
        if sum(bool(order) for order in orders) < 2:
            st.warning("请至少给两张不同的订单各选一种商品，再生成推荐。")
            st.session_state.pop("manual_result", None)
        else:
            ids, counts = order_features(orders, code_to_id)
            st.session_state.manual_result = (snapshot, rank(ids, counts, pop, w))
    saved = st.session_state.get("manual_result")
    if saved and saved[0] == snapshot:
        st.success(f"已按你刚录入的 {sum(bool(v) for v in orders)} 张订单实时重新计算。")
        show(saved[1])
    elif saved:
        st.info("订单已经修改。再点一次「生成我的推荐」查看新结果。")

@st.cache_resource
def text_catalog():
    return catalog(data)

@st.cache_resource
def semantic_catalog():
    return Semantic(text_catalog())

with cold:
    st.subheader("没买过也能推荐")
    st.write("告诉我你想买什么、给谁用，或者打算做什么。不需要历史订单。")
    st.caption("只填购物需求，不填姓名、地址或手机号。只从课程项目的商品目录里推荐，不提供实时库存、价格或下单。")
    with st.form("cold_search_form", border=False):
        request = st.text_input("你想找什么？", max_chars=160,
                                placeholder="例如：周末想和室友烤纸杯蛋糕，想买点烘焙用品")
        search = st.form_submit_button("按这句话推荐", type="primary")
    if search:
        if len(request.strip()) < 2 or not any(c.isalnum() for c in request):
            st.info("先写一句购物需求，例如「我想买几个能装午饭的盒子」。")
            st.session_state.pop("cold_result",None)
        else:
            with st.spinner("正在匹配商品，首次使用可能需要加载模型…"):
                try:
                    engine = semantic_catalog()
                except Exception:
                    engine = None
                hits, keywords, _ = recommend(request,text_catalog(),engine)
                st.session_state.cold_result = (hits,keywords,engine is not None)
    if "cold_result" in st.session_state:
        hits, keywords, semantic_on = st.session_state.cold_result
        if not semantic_on:
            st.warning("语义模型暂不可用，目前只显示关键词匹配，不是语义推荐。")
        if not hits:
            st.info("在当前目录里没有找到足够匹配的商品。可以换一个更具体的用品或场景。")
        else:
            st.markdown("#### 按需求推荐")
            for n,i in enumerate(hits,1):
                row=text_catalog()[i]
                st.write(f"{n}. {row.name}")
                st.caption(f"编号：{row.sku}" + (" ｜ 类别："+"、".join(row.label) if row.label else ""))
            if semantic_on:
                st.caption("用预训练多语言模型读取中文需求和商品名称，按相似度推荐；常见词辅助排序。")
        if semantic_on:
            with st.expander("对照：只按关键词匹配"):
                if keywords:
                    for n,i in enumerate(keywords,1):
                        row=text_catalog()[i]
                        st.write(f"{n}. {row.name}（{row.sku}）")
                else:
                    st.write("没有直接匹配到目录关键词。")
    st.caption("模型来源：[Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small)。此入口看的是当下需求，和下一单预测分开评估。")

with replay:
    st.subheader("用真实测试订单验一次")
    st.caption("来自 UCI Online Retail 的独立测试时段。只用这位顾客此前的订单计算，再揭晓真实下一单。这几张小票只供现场验证，不代替正式测试集。")
    sample = st.selectbox("选一组回测", range(len(cases)), format_func=lambda n: f"真实案例 {n+1:02d}", key="replay_case")
    if st.session_state.get("replay_current") != sample:
        st.session_state.replay_current = sample
        st.session_state.replay_predicted = False
        st.session_state.replay_revealed = False
    case = cases[sample]
    with st.expander(f"查看模型看到的 {len(case['history'])} 张历史订单", expanded=True):
        for i, (order, outside) in enumerate(zip(case["history"], case["outside_history"]), 1):
            shown = "、".join(f"{name(code_to_id[s])} [{s}]" for s in order) or "无目录内商品"
            st.write(f"历史订单 {i}：{shown}" + (f"（另有 {outside} 种在目录外）" if outside else ""))
    if st.button("用历史订单预测", type="primary", key="replay_predict"):
        st.session_state.replay_predicted = True
        st.session_state.replay_revealed = False
    if st.session_state.replay_predicted:
        ids, counts = order_features(case["history"], code_to_id)
        # Ranking receives only history, not the next-order labels.
        predictions = rank(ids, counts, pop, w)
        if st.button("揭晓真实下一单", key="replay_reveal"):
            st.session_state.replay_revealed = True
        target = set(case["target"]) if st.session_state.replay_revealed else None
        show(predictions, target)
        if target is not None:
            st.markdown("#### 真实下一单")
            st.write("、".join([f"{name(code_to_id[s])} [{s}]" for s in case["target"]] +
                              [s+"（目录外）" for s in case["outside_target"]]))
            for label in COLUMNS:
                hits = len({vocab[i] for i in predictions[label]} & target)
                st.write(f"{label}：前三推荐命中 {hits} 件" if hits else f"{label}：前三推荐未命中")
            st.caption("正式实验按订单计分：前三只要对上一件就算这张订单命中。单个案例不能代表整体表现。")

with examples:
    st.subheader("还没想好填什么？")
    st.caption("这里的顾客画像是模拟的；三个榜单仍现场计算。")
    profile = st.selectbox("选择示例顾客", list(data["profiles"]), key="example_profile")
    if st.button("生成示例推荐", key="example_predict"):
        st.session_state.example_choice = profile
    if st.session_state.get("example_choice") == profile:
        ids, counts = data["profiles"][profile]
        st.write("买过的商品：" + "、".join(name(i) for i in ids))
        show(rank(ids, counts, pop, w))

st.divider()
st.caption("数据：UCI Online Retail（Chen, 2015，CC BY 4.0）｜[数据集与许可](https://doi.org/10.24432/C5BW33)。预测范围限于此训练目录，不代表实时销售转化。")
