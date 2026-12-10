# -*- coding: utf-8 -*-
"""
Flask Web 应用：相似用户 / 相似商品 展示
==========================================
页面：
  /                首页（样本用户与样本商品入口）
  /guess           猜你喜欢：登录用户的个性化推荐流（分页 + 实时插入）
  /login           演示账号登录（3 个账号对应真实 CustomerID）
  /user/<uid>      用户详情页：用户画像 + Top 相似用户（共同购买明细）
  /product/<code>  商品详情页：商品信息 + Top 相似商品（相似度/共购人数）

作业接口（JSON，供"猜你喜欢"页前端调用）：
  GET  /api/feed?page=N          分页拉取当前用户的个性化推荐流
  GET  /api/similar/<code>       实时插入用：某商品的相似商品卡片
  POST /api/behavior             行为上报（点击日志，jsonl 落盘）
"""
import os
import json
import time
import numpy as np
import pandas as pd
from flask import (Flask, abort, jsonify, redirect, render_template,
                   request, send_from_directory, session, url_for)

from utils.data_loader import (load_transactions, load_products, product_image,
                               PROJECT_ROOT, MODEL_DIR)
from recommender.cf_engine import CFEngine
from recommender.feed_engine import FeedEngine

# ----------------------------------------------------------------------
# 全局初始化：启动时加载一次模型与画像数据
# ----------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = "recommender-demo-secret"    # session 签名密钥（演示环境固定值）

engine = CFEngine.load()                       # 预计算的协同过滤模型
tx = load_transactions()                       # 清洗后的交易数据（画像用）
products = load_products()                     # 商品中文信息
prod_map = products.set_index(products["StockCode"].astype(str)).to_dict("index")

with open(os.path.join(MODEL_DIR, "analysis_stats.json"), encoding="utf-8") as f:
    STATS = json.load(f)                       # 统计结果（样本选择在其中）

# 用户-商品矩阵的便捷引用
MAT = engine.user_item
USER_BOUGHT = np.asarray(MAT.sum(axis=1)).ravel()        # 每用户购买商品种数
ITEM_BUYERS = np.asarray(MAT.sum(axis=0)).ravel()        # 每商品购买用户数
ITEM_QTY = tx.groupby(tx["StockCode"].astype(str))["Quantity"].sum().to_dict()

# 每个用户的类目偏好（购买金额 Top 类目）
user_cat = (
    tx.merge(products[["StockCode", "Product_Category"]].drop_duplicates("StockCode"),
             on="StockCode", how="left")
      .fillna({"Product_Category": "其他"})
)
USER_CATS = {
    int(uid): g.groupby("Product_Category")["Amount"].sum().sort_values(ascending=False)
    for uid, g in user_cat.groupby("CustomerID")
}

# ----------------------------------------------------------------------
# "猜你喜欢"：演示账号 + 推荐流引擎 + 行为日志
# ----------------------------------------------------------------------
# 3 个演示账号，分别绑定数据集中的真实 CustomerID（不同人看到不同流）
DEMO_ACCOUNTS = {
    "user_a": {"password": "demo123", "uid": 16272, "label": "演示用户 A（16272）"},
    "user_b": {"password": "demo123", "uid": 14288, "label": "演示用户 B（14288）"},
    "user_c": {"password": "demo123", "uid": 12732, "label": "演示用户 C（12732）"},
}
feed_engine = FeedEngine(engine)          # 推荐流引擎（复用预计算的 CF 模型）

# 行为日志落盘路径：outputs/behavior/click_log.jsonl（每行一条 JSON）
BEHAVIOR_DIR = os.path.join(PROJECT_ROOT, "outputs", "behavior")
BEHAVIOR_LOG = os.path.join(BEHAVIOR_DIR, "click_log.jsonl")


def product_card(code: str) -> dict:
    """组装单个商品的基础信息，供模板渲染（缺中文名时回退英文名）。"""
    info = prod_map.get(code, {})
    name_cn = info.get("Chinese_Description") or info.get("Description") or f"商品 {code}"
    category = info.get("Product_Category") or "未标注"
    return {
        "code": code,
        "name_cn": name_cn,
        "desc_en": info.get("Description", code),
        "category": category,
        "img": product_image(code, category),      # 商品实物图（无图时为空串）
        "buyers": int(ITEM_BUYERS[engine.item_index[code]]),
        "qty": int(ITEM_QTY.get(code, 0)),
    }


# ----------------------------------------------------------------------
# 路由
# ----------------------------------------------------------------------
@app.route("/")
def index():
    """首页：样本入口卡片。"""
    # 样本商品补上实物图
    samples = []
    for p in STATS["samples"]["products"]:
        p = dict(p)
        p["img"] = product_image(str(p.get("code", "")), p.get("category", ""))
        samples.append(p)
    return render_template(
        "index.html",
        user_samples=STATS["samples"]["users"],
        product_samples=samples,
    )


# 技术设计文档（时序图 / 数据与存储设计 / 接口清单）静态访问
DOCS_DIR = os.path.join(PROJECT_ROOT, "docs")


@app.route("/docs/<path:name>")
def docs_page(name: str):
    """把项目 docs/ 下的技术设计文档挂到 Web 上，页脚与顶栏可直接打开。"""
    return send_from_directory(DOCS_DIR, name)


@app.route("/user/<int:uid>")
def user_page(uid: int):
    """用户详情页：画像 + 相似用户列表。"""
    if uid not in engine.user_index:
        abort(404)
    bought_codes = engine.unique_items[MAT[engine.user_index[uid]].toarray().ravel() > 0]
    cats = USER_CATS.get(uid, pd.Series(dtype=float))
    user = {
        "uid": uid,
        "n_items": int(USER_BOUGHT[engine.user_index[uid]]),
        "n_orders": int(tx.loc[tx["CustomerID"] == uid, "InvoiceNo"].nunique()),
        "total_amount": float(tx.loc[tx["CustomerID"] == uid, "Amount"].sum()),
        "top_cats": [(c, round(v, 1)) for c, v in cats.head(3).items()],
        "bought_preview": [product_card(str(c)) for c in bought_codes[:8]],
    }
    # Top-8 相似用户，附共同购买商品（中文，前 10 个）
    neighbors = []
    for nid, sim, common in engine.similar_users(uid, k=8):
        neighbors.append({
            "uid": nid,
            "sim": sim,
            "n_common": len(common),
            "common_preview": [product_map_name(c) for c in common[:10]],
        })
    return render_template("user.html", user=user, neighbors=neighbors)


@app.route("/product/<code>")
def product_page(code: str):
    """商品详情页：商品信息 + 相似商品列表（基础版与惩罚版对照）。"""
    code = str(code)
    if code not in engine.item_index:
        abort(404)
    # 每个相似商品的共同购买用户数 |N(i) ∩ N(j)|
    vec = MAT[:, engine.item_index[code]].toarray().ravel() > 0
    card = product_card(code)

    def build_neighbors(sim_list):
        out = []
        for c, sim in sim_list:
            nv = MAT[:, engine.item_index[c]].toarray().ravel() > 0
            out.append({**product_card(c), "sim": sim,
                        "co_users": int((vec & nv).sum())})
        return out

    neighbors = build_neighbors(engine.similar_items(code, k=8))
    neighbors_pen = build_neighbors(engine.similar_items(code, k=8, penalized=True))
    return render_template("product.html", p=card,
                           neighbors=neighbors, neighbors_pen=neighbors_pen)


def product_map_name(code: str) -> str:
    """取商品中文名（缺失时退回英文描述）。"""
    info = prod_map.get(str(code), {})
    return info.get("Chinese_Description") or info.get("Description", str(code))


# ----------------------------------------------------------------------
# 登录 / 登出（session 绑定用户身份）
# ----------------------------------------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    """演示登录：三个账号一键选择，session 记录 CustomerID。"""
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        account = DEMO_ACCOUNTS.get(username)
        # 演示环境校验密码；生产环境应走 API 服务端的加密登录
        if account is None or request.form.get("password") != account["password"]:
            return render_template("login.html", accounts=DEMO_ACCOUNTS,
                                   error="账号或密码错误"), 401
        session["uid"] = account["uid"]           # 鉴权后绑定用户身份
        session["username"] = username
        return redirect(url_for("guess"))
    return render_template("login.html", accounts=DEMO_ACCOUNTS)


@app.route("/logout")
def logout():
    """退出登录：清空 session 并回登录页。"""
    session.clear()
    return redirect(url_for("login"))


def current_user():
    """从 session 取当前登录用户；未登录返回 None。"""
    uid = session.get("uid")
    return uid if uid is not None else None


# ----------------------------------------------------------------------
# 猜你喜欢（页面 + 3 个 JSON 接口）
# ----------------------------------------------------------------------
@app.route("/guess")
def guess():
    """猜你喜欢页：个性化推荐流骨架，数据由 /api/feed 异步分页拉取。"""
    uid = current_user()
    if uid is None:
        return redirect(url_for("login"))
    bought = feed_engine.user_bought.get(uid, set())
    return render_template("guess.html",
                           uid=uid,
                           username=session.get("username"),
                           n_bought=len(bought))


@app.route("/api/feed")
def api_feed():
    """分页拉取当前用户的个性化推荐流（召回->精排->打散后的结果）。"""
    uid = current_user()
    if uid is None:
        return jsonify({"code": 40100, "message": "未登录"}), 401
    try:
        page = max(1, int(request.args.get("page", "1")))
    except ValueError:
        return jsonify({"code": 40001, "message": "page 须为整数"}), 400
    return jsonify({"code": 0, "data": feed_engine.page(uid, page)})


@app.route("/api/similar/<code>")
def api_similar(code):
    """实时插入用：返回点击商品的相似商品卡片（流行度惩罚版 Top-N）。"""
    uid = current_user()
    if uid is None:
        return jsonify({"code": 40100, "message": "未登录"}), 401
    code = str(code)
    if code not in engine.item_index:
        return jsonify({"code": 40401, "message": "商品不存在：%s" % code}), 404
    top_n = min(6, max(1, int(request.args.get("top_n", "4"))))
    return jsonify({"code": 0, "data": {
        "stock_code": code,
        "items": feed_engine.insert_similar(code, uid, top_n=top_n)}})


@app.route("/api/behavior", methods=["POST"])
def api_behavior():
    """行为上报：点击日志追加写入 jsonl（行为采集服务最小实现）。"""
    uid = current_user()
    if uid is None:
        return jsonify({"code": 40100, "message": "未登录"}), 401
    body = request.get_json(silent=True) or {}
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "uid": uid,
        "action": body.get("action", "click"),
        "stock_code": str(body.get("stock_code", "")),
        "source": body.get("source", "guess"),
    }
    os.makedirs(BEHAVIOR_DIR, exist_ok=True)
    with open(BEHAVIOR_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return jsonify({"code": 0, "message": "behavior logged"})


if __name__ == "__main__":
    # 监听地址与端口支持环境变量覆盖，便于不同场景切换：
    #   本机独享（默认）        RECO_HOST=127.0.0.1
    #   局域网内其他电脑访问    RECO_HOST=0.0.0.0  （配合防火墙放行端口）
    # 注意：host=0.0.0.0 会让同一网络内的所有设备都能访问，仅在可信网络使用。
    host = os.getenv("RECO_HOST", "127.0.0.1")
    port = int(os.getenv("RECO_PORT", "5000"))
    print("[web] listening on http://%s:%d  (host=%s)" % (host, port, host))
    app.run(host=host, port=port, debug=False, threaded=True)
