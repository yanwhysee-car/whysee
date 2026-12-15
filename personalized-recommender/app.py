from pathlib import Path
import json
import numpy as np
import streamlit as st

st.set_page_config(page_title="顾客个性化商品推荐", page_icon="🛍️", layout="wide")
base = Path(__file__).resolve().parent

@st.cache_resource
def load():
    data = json.loads((base / "demo_inputs.json").read_text(encoding="utf-8"))
    with np.load(base / "model.npz", allow_pickle=False) as file:
        w = {key: file[key] for key in file.files}
    return data, w

data, w = load()
pop = np.array(data["popularity"], dtype=np.float32)
st.title("顾客个性化商品推荐")
st.write("选择一个示例顾客，看购买历史怎样改变推荐。")
st.caption("演示顾客的购买记录是虚拟例子；推荐由使用 UCI Online Retail 真实订单训练的模型实时计算。")
with st.form("profiles"):
    choice = st.selectbox("示例顾客", list(data["profiles"]))
    run = st.form_submit_button("生成推荐", type="primary")
if run: st.session_state["choice"] = choice
if "choice" not in st.session_state:
    st.info("先选示例顾客，再点「生成推荐」。")
    st.stop()
label = st.session_state["choice"]
ids, counts = data["profiles"][label]
weight = np.log1p(np.array(counts, dtype=np.float32))
vec = (w["embedding_weight"][ids]*weight[:,None]).sum(axis=0)/weight.sum()
hidden = np.maximum(w["mlp_0_weight"] @ vec + w["mlp_0_bias"], 0)
neural = w["mlp_3_weight"] @ hidden + w["mlp_3_bias"]
freq = .99*pop/pop.max()
freq[ids] += counts
def show(ranking):
    for n,i in enumerate(np.argsort(-ranking, kind="stable")[:3], 1):
        st.markdown(f"**{n}. {data['names'][i] or '无商品名'}**")
        st.caption("商品编号：" + data["vocab"][i])
st.subheader(label)
st.write("示例购买过：" + "、".join(data["names"][i] for i in ids))
left, mid, right = st.columns(3)
with left:
    st.markdown("#### 神经网络")
    show(neural)
with mid:
    st.markdown("#### 个人常买")
    show(freq)
with right:
    st.markdown("#### 全店热卖（对照）")
    show(pop)
st.caption("数据来源：UCI Online Retail（Chen, 2015），DOI: 10.24432/C5BW33。")
