# -*- coding: utf-8 -*-
"""
阶段二 · Web 演示：相似商品推荐

功能：选定一个商品，同时展示 CBOW 与 Skip-gram 两个模型给出的 Top-N 相似商品，
     每条目显示【排名 / 中文商品名 / 商品编码 / 相似度分数 / 所属品类】。

启动：
    .venv\\Scripts\\python.exe web\\app.py
然后浏览器访问 http://127.0.0.1:5000/

实现要点
--------
1. 服务启动时一次性把两个模型的「商品-商品余弦相似度矩阵」算好放内存，
   之后每次查询只是查表 + 排序，响应时间在毫秒级。
2. 相似度矩阵由 src/embed_eval.build_similarity_matrix 生成（向量 L2 归一化后做矩阵乘），
   与离线评估用的是同一套算法，保证「评估结论」和「线上演示」结果一致。
"""
import os
import sys

from flask import Flask, render_template, request
from gensim.models import KeyedVectors

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config.settings import MODEL_DIR, PRODUCT_CSV, CLEAN_TRANSACTION_CSV  # noqa: E402
from src.embed_eval import build_similarity_matrix, get_frequency_from_sequences  # noqa: E402
from src.sequence import build_category_map, build_display_name_map  # noqa: E402

import io  # noqa: E402

from config.settings import SEQUENCES_TXT  # noqa: E402

app = Flask(__name__)

# ================= 服务启动时加载资源 =================
print("正在加载模型与商品信息，请稍候 ...")

# 商品名以中文为主；主表未收录的商品回退为交易表里的英文原名
NAME_MAP, HAS_CN = build_display_name_map(PRODUCT_CSV, CLEAN_TRANSACTION_CSV)
CATE_MAP = build_category_map(PRODUCT_CSV)

# 商品热度排序，用于下拉框里优先展示常见商品
with io.open(SEQUENCES_TXT, "r", encoding="utf-8") as f:
    SEQUENCES = [line.strip().split() for line in f if line.strip()]
FREQ = get_frequency_from_sequences(SEQUENCES)

MODELS = {}
for tag, fname, label in (
    ("cbow", "wv_cbow.kv", "CBOW"),
    ("sg", "wv_sg.kv", "Skip-gram"),
):
    kv = KeyedVectors.load(os.path.join(MODEL_DIR, fname))
    sim, keys = build_similarity_matrix(kv)
    MODELS[tag] = {"sim": sim, "keys": keys, "label": label, "kv": kv}
    print("  已加载 %-10s %d 个商品向量" % (label, len(keys)))

KEYS = MODELS["cbow"]["keys"]
# 下拉框候选：按热度降序，只保留有向量且有中文名的商品
HOT_ITEMS = [
    {"code": c, "name": NAME_MAP.get(c, c), "freq": f}
    for c, f in sorted(FREQ.items(), key=lambda x: x[1], reverse=True)
    if c in KEYS and c in NAME_MAP
]
print("加载完成，共 %d 个可选商品\n" % len(HOT_ITEMS))


def query_similar(tag, code, top_n=10):
    """
    查询某个模型下与 code 最相似的 top_n 个商品。
    返回 [(排名, 中文名, 编码, 分数, 品类, 是否同类), ...]
    """
    model = MODELS[tag]
    keys, sim = model["keys"], model["sim"]
    if code not in keys:
        return []
    idx = keys.index(code)
    row = sim[idx].copy()
    row[idx] = -1.0                       # 排除自身
    order = [_j for _j in (-row).argsort()[:top_n]]

    my_cat = CATE_MAP.get(code, None)
    out = []
    for rank, j in enumerate(order, 1):
        c = keys[j]
        cat = CATE_MAP.get(c, "—")
        out.append({
            "rank": rank,
            "name": NAME_MAP.get(c, c),
            "code": c,
            "score": round(float(row[j]), 4),
            "category": cat,
            "same": (my_cat is not None and cat == my_cat),  # 是否与原商品同类
            "has_cn": c in HAS_CN,                          # 是否取到了中文名
        })
    return out


@app.route("/")
def index():
    """首页：默认展示热度第一的商品，并支持通过 URL 参数切换商品 / Top-N。"""
    code = request.args.get("code", None)
    top_n = int(request.args.get("topn", 10))

    if not code or code not in KEYS:
        code = HOT_ITEMS[0]["code"]

    source = {
        "code": code,
        "name": NAME_MAP.get(code, code),
        "category": CATE_MAP.get(code, "—"),
        "freq": FREQ.get(code, 0),
        "has_cn": code in HAS_CN,
    }

    results = {
        "cbow": query_similar("cbow", code, top_n),
        "sg": query_similar("sg", code, top_n),
    }

    return render_template(
        "index.html",
        source=source,
        results=results,
        items=HOT_ITEMS[:60],      # 下拉框只放前 60 个热门商品，避免页面过长
        topn=top_n,
        vocab_size=len(KEYS),
        model_labels={tag: MODELS[tag]["label"] for tag in MODELS},
    )


@app.route("/api/similar")
def api_similar():
    """JSON 接口，便于后续扩展（如前端异步刷新）。"""
    code = request.args.get("code", HOT_ITEMS[0]["code"])
    top_n = int(request.args.get("topn", 10))
    return {
        "code": code,
        "name": NAME_MAP.get(code, code),
        "cbow": query_similar("cbow", code, top_n),
        "sg": query_similar("sg", code, top_n),
    }


if __name__ == "__main__":
    # host=127.0.0.1 仅本机访问，避免局域网暴露
    app.run(host="127.0.0.1", port=5000, debug=False)
