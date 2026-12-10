# -*- coding: utf-8 -*-
"""
电商推荐服务开放 API（Flask）
============================
角色：服务端工程师
配套文档：《电商推荐服务 API 接口文档（含自测验收）》

接口清单（全部位于 /api/v1 前缀下）：
  1  GET  /api/v1/health                        健康检查（免鉴权）
  2  GET  /api/v1/security/public-key           获取 RSA 公钥（免鉴权，敏感字段加密用）
  3  POST /api/v1/auth/register                 注册（敏感字段：密码，混合加密上送）
  4  POST /api/v1/auth/login                    登录（同上，成功签发 Token）
  5  GET  /api/v1/products/<stock_code>         商品详情（免鉴权）
  6  GET  /api/v1/products/<stock_code>/similar 相似商品推荐（需 Token）
  7  GET  /api/v1/users/<uid>/similar-users     相似用户推荐（需 Token）

统一响应结构：{"code", "message", "data", "request_id", "server_time"}
业务数据全部来自本项目已训练的协同过滤模型（model/cf_results.pkl），真实可复现。
"""
import json
import os
import re
import sys
import time
import uuid

import numpy as np
from flask import Flask, g, jsonify, request

# 保证以任意工作目录启动时都能 import 项目内模块
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from recommender.cf_engine import CFEngine                       # noqa: E402
from utils.data_loader import load_products, load_transactions   # noqa: E402
from api.security_utils import (                                 # noqa: E402
    KeyPairManager, SensitiveDecryptError, TokenManager,
    decrypt_sensitive_field, hash_password, verify_password)

APP_VERSION = "1.0.0"
_started_at = time.time()

app = Flask(__name__)

# ----------------------------------------------------------------------
# 全局初始化（启动时一次性加载，与 Web 展示端 app.py 同源）
# ----------------------------------------------------------------------
engine = CFEngine.load()                       # 预计算协同过滤模型
tx = load_transactions()
products = load_products()
prod_map = products.set_index(products["StockCode"].astype(str)).to_dict("index")
ITEM_BUYERS = np.asarray(engine.user_item.sum(axis=0)).ravel()   # 每商品购买用户数

keypair = KeyPairManager()                     # RSA 密钥对（内存持有）
tokens = TokenManager()                        # Token 签发/校验

# 用户库：开发环境用 JSON 文件模拟数据库；生产环境换 DB，接口不变
USER_STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.json")


def _load_users():
    if os.path.exists(USER_STORE):
        with open(USER_STORE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_users(users):
    with open(USER_STORE, "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)


USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{4,32}$")   # 用户名规则：4~32 位字母/数字/下划线

# ----------------------------------------------------------------------
# 统一响应结构与公共头
# ----------------------------------------------------------------------
def ok(data=None, message="success", http_status=200):
    """成功响应：code=0。"""
    resp = jsonify({"code": 0, "message": message, "data": data,
                    "request_id": g.request_id,
                    "server_time": time.strftime("%Y-%m-%dT%H:%M:%S+08:00")})
    resp.status_code = http_status
    return resp


def err(code, message, http_status):
    """失败响应：code=业务错误码（非 0）。"""
    resp = jsonify({"code": code, "message": message, "data": None,
                    "request_id": g.request_id,
                    "server_time": time.strftime("%Y-%m-%dT%H:%M:%S+08:00")})
    resp.status_code = http_status
    return resp


@app.before_request
def _assign_request_id():
    """每请求分配 request_id：优先透传客户端的 X-Request-Id，便于全链路追踪。"""
    g.request_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:16]


@app.after_request
def _common_headers(resp):
    resp.headers["X-Request-Id"] = g.request_id
    resp.headers["Content-Type"] = "application/json; charset=utf-8"
    return resp


def require_token(func):
    """Token 鉴权装饰器：缺失 -> 40101，无效/过期 -> 40102。"""
    from functools import wraps

    @wraps(func)
    def wrapper(*args, **kwargs):
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return err(40101, "缺少访问凭证，请先登录并在 Authorization 头携带 Bearer Token", 401)
        payload, reason = tokens.verify(auth[len("Bearer "):].strip())
        if payload is None:
            return err(40102, "访问凭证无效或已过期：%s" % reason, 401)
        g.uid, g.username = payload["uid"], payload["sub"]
        return func(*args, **kwargs)
    return wrapper


def _product_brief(code: str) -> dict:
    """商品基础信息（缺中文名时回退英文名）。"""
    info = prod_map.get(code, {})
    return {
        "stock_code": code,
        "name_cn": info.get("Chinese_Description") or info.get("Description") or ("商品 " + code),
        "description_en": info.get("Description", code),
        "category": info.get("Product_Category") or "未标注",
    }


# ----------------------------------------------------------------------
# 接口 1：健康检查
# ----------------------------------------------------------------------
@app.route("/api/v1/health", methods=["GET"])
def health():
    return ok({"status": "UP", "service": "recommender-api",
               "version": APP_VERSION,
               "uptime_seconds": round(time.time() - _started_at, 1)})


# ----------------------------------------------------------------------
# 接口 2：获取 RSA 公钥
# ----------------------------------------------------------------------
@app.route("/api/v1/security/public-key", methods=["GET"])
def public_key():
    return ok(keypair.describe())


# ----------------------------------------------------------------------
# 接口 3/4：注册 / 登录（敏感字段混合加密）
# ----------------------------------------------------------------------
def _decrypted_password_or_error(body):
    """从请求体解出密码明文；失败返回 (None, 错误响应)。"""
    try:
        return decrypt_sensitive_field(keypair, body, "password"), None
    except SensitiveDecryptError as exc:
        return None, err(40012, "敏感字段解密失败：%s" % exc, 400)


@app.route("/api/v1/auth/register", methods=["POST"])
def register():
    body = request.get_json(silent=True) or {}
    username = (body.get("username") or "").strip()
    if not username or not USERNAME_RE.match(username):
        return err(40001, "username 非法：须为 4~32 位字母/数字/下划线", 400)
    password, dec_err = _decrypted_password_or_error(body)
    if dec_err is not None:
        return dec_err
    if len(password) < 8:
        return err(40001, "password 强度不足：至少 8 位", 400)
    users = _load_users()
    if username in users:
        return err(40010, "用户名已存在：%s" % username, 409)
    salt_hex, hash_hex = hash_password(password)          # 明文即刻散列，不落盘
    user_id = int(time.time() * 1000) % 10**10            # dev 环境：毫秒时间戳派生
    users[username] = {"user_id": user_id, "salt": salt_hex,
                       "password_hash": hash_hex,
                       "created_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00")}
    _save_users(users)
    return ok({"user_id": user_id, "username": username, "created_at": users[username]["created_at"]},
              "register success", 201)


@app.route("/api/v1/auth/login", methods=["POST"])
def login():
    body = request.get_json(silent=True) or {}
    username = (body.get("username") or "").strip()
    if not username:
        return err(40001, "username 不能为空", 400)
    password, dec_err = _decrypted_password_or_error(body)
    if dec_err is not None:
        return dec_err
    user = _load_users().get(username)
    # 用户不存在与密码错误返回同一错误码，防用户名枚举
    if user is None or not verify_password(password, user["salt"], user["password_hash"]):
        return err(40011, "用户名或密码错误", 401)
    token = tokens.issue(user["user_id"], username)
    return ok({"user_id": user["user_id"], "username": username, **token}, "login success")


# ----------------------------------------------------------------------
# 接口 5：商品详情
# ----------------------------------------------------------------------
@app.route("/api/v1/products/<code>", methods=["GET"])
def product_detail(code):
    if code not in engine.item_index:
        return err(40401, "商品不存在：%s" % code, 404)
    brief = _product_brief(code)
    brief["buyers_count"] = int(ITEM_BUYERS[engine.item_index[code]])
    return ok(brief)


# ----------------------------------------------------------------------
# 接口 6：相似商品推荐（需 Token）
# ----------------------------------------------------------------------
@app.route("/api/v1/products/<code>/similar", methods=["GET"])
@require_token
def product_similar(code):
    if code not in engine.item_index:
        return err(40401, "商品不存在：%s" % code, 404)
    # top_n 越界 -> 40002；algo 取值约束 -> 40001
    try:
        top_n = int(request.args.get("top_n", "8"))
    except ValueError:
        return err(40001, "top_n 须为整数", 400)
    if not 1 <= top_n <= 20:
        return err(40002, "top_n 取值越界：应在 1~20 之间", 400)
    algo = request.args.get("algo", "cosine")
    if algo not in ("cosine", "penalized"):
        return err(40001, "algo 仅支持 cosine（基础余弦）或 penalized（流行度惩罚）", 400)
    pairs = engine.similar_items(code, k=top_n, penalized=(algo == "penalized"))
    items = [dict(_product_brief(n), similarity=round(s, 4)) for n, s in pairs]
    return ok({"stock_code": code, "name_cn": _product_brief(code)["name_cn"],
               "algorithm": algo, "count": len(items), "items": items})


# ----------------------------------------------------------------------
# 接口 7：相似用户推荐（需 Token）
# ----------------------------------------------------------------------
@app.route("/api/v1/users/<int:uid>/similar-users", methods=["GET"])
@require_token
def user_similar(uid):
    if uid not in engine.user_index:
        return err(40401, "用户不存在：%d" % uid, 404)
    try:
        top_n = int(request.args.get("top_n", "8"))
    except ValueError:
        return err(40001, "top_n 须为整数", 400)
    if not 1 <= top_n <= 20:
        return err(40002, "top_n 取值越界：应在 1~20 之间", 400)
    pairs = engine.similar_users(uid, k=top_n)
    # 响应瘦身设计：common_items 只返回商品码数组（详情走 /products/{code} 查询），
    # 避免嵌套商品对象把响应体撑大；明细最多给 5 个码
    users = [{
        "customer_id": nid,
        "similarity": round(sim, 4),
        "common_items_count": len(common),
        "common_items": [str(c) for c in common[:5]],
    } for nid, sim, common in pairs]
    return ok({"customer_id": uid, "count": len(users), "users": users})


# ----------------------------------------------------------------------
# 404 兜底与启动入口
# ----------------------------------------------------------------------
@app.errorhandler(404)
def _not_found(_e):
    return err(40401, "接口路径不存在，请核对 URL 与版本前缀 /api/v1", 404)


if __name__ == "__main__":
    print("[api] key_id =", keypair.key_id)
    print("[api] listening on http://127.0.0.1:5001  (生产环境强制 HTTPS)")
    app.run(host="127.0.0.1", port=5001, debug=False)
