import streamlit as st
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = ("山鸢尾", "变色鸢尾", "维吉尼亚鸢尾")
FEATURES = ("花萼长度", "花萼宽度", "花瓣长度", "花瓣宽度")
EXAMPLES = {
    "山鸢尾样本": (5.1, 3.5, 1.4, 0.2),
    "变色鸢尾样本": (7.0, 3.2, 4.7, 1.4),
    "维吉尼亚鸢尾样本": (6.3, 3.3, 6.0, 2.5),
}

@st.cache_resource
def train():
    data = load_iris()
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(data.data, data.target)

st.set_page_config(page_title="鸢尾花识别", page_icon="🌱")
st.title("鸢尾花识别")
st.write("选一个样本，或输入四项长度。点击「识别」后，小模型会预测花的种类。")
preset = st.selectbox("示例", [*EXAMPLES, "自定义"])
defaults = EXAMPLES.get(preset, EXAMPLES["山鸢尾样本"])
with st.form("measurements"):
    cols = st.columns(2)
    values = [
        cols[i % 2].number_input(f"{label}（厘米）", min_value=0.1, max_value=15.0,
                                 value=defaults[i], step=0.1, key=f"{preset}-{i}")
        for i, label in enumerate(FEATURES)
    ]
    submit = st.form_submit_button("识别")
if submit:
    probabilities = train().predict_proba([values])[0]
    best = max(range(len(LABELS)), key=lambda i: probabilities[i])
    st.success(f"预测结果：{LABELS[best]}")
    for label, probability in zip(LABELS, probabilities):
        st.progress(float(probability), text=f"{label}：{probability:.1%}")
st.caption("教学示例：用 scikit-learn 自带的 Iris 数据集训练。无需 GPU、API 密钥或上传数据。")
