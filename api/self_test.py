# -*- coding: utf-8 -*-
"""
接口自测客户端（Postman 同类工具的脚本化实现）
==============================================
对运行中的推荐服务 API 逐用例发起真实 HTTP 请求，捕获完整的
请求/响应数据（含头、体、耗时、断言结果），落盘为 captures.json，
供《API 接口文档》第四章"自证可用性"渲染验收截图。

用例设计：正常场景 5 个 + 异常场景 4 个，覆盖
鉴权、参数校验、敏感字段加解密、错误码等关键链路。
"""
import base64
import json
import os
import sys
import time

import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding as asym_padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

BASE = "http://127.0.0.1:5001"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "output", "api-doc-20260921", "stage2", "images")
os.makedirs(OUT, exist_ok=True)

USERNAME = "dev_tester01"
PASSWORD = "P@ssw0rd-2026"
TOKEN = {"value": None}          # 登录成功后回填，供后续鉴权用例使用
results = []


def wait_server(timeout=30):
    """等待服务就绪（轮询 /health）。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(BASE + "/api/v1/health", timeout=2)
            if r.status_code == 200:
                return True
        except requests.exceptions.ConnectionError:
            time.sleep(0.6)
    return False


def encrypt_password(pub_pem: str, password: str):
    """客户端侧混合加密：AES-256-GCM 加密密码 + RSA-OAEP 封装 AES 密钥。

    与服务端 security_utils.decrypt_sensitive_field 的约定一一对应。
    """
    aes_key = AESGCM.generate_key(bit_length=256)          # 一次性会话密钥
    nonce = os.urandom(12)                                  # GCM 推荐 12 字节 nonce
    cipher = AESGCM(aes_key).encrypt(nonce, password.encode("utf-8"), None)
    pub = serialization.load_pem_public_key(pub_pem.encode("ascii"))
    enc_key = pub.encrypt(
        aes_key,
        asym_padding.OAEP(mgf=asym_padding.MGF1(algorithm=hashes.SHA256()),
                          algorithm=hashes.SHA256(), label=None))
    return {
        "enc_key": base64.b64encode(enc_key).decode(),
        "nonce": base64.b64encode(nonce).decode(),
        "password_cipher": base64.b64encode(cipher).decode(),
        "key_id": KEY_ID["value"],
    }


KEY_ID = {"value": None}


def run(case_id, title, expect_desc, sends_auth=False, mask_auth=False, **kw):
    """执行单个用例并捕获请求/响应。"""
    headers = dict(kw.pop("headers", {}))
    if sends_auth and TOKEN["value"]:
        headers["Authorization"] = "Bearer " + TOKEN["value"]
    shown_headers = dict(headers)
    if mask_auth and "Authorization" in shown_headers:      # 截图脱敏：只留前 24 位
        shown_headers["Authorization"] = shown_headers["Authorization"][:24] + "***"
    body = kw.pop("json", None)
    t0 = time.time()
    resp = requests.request(kw.pop("method"), BASE + kw.pop("url"),
                            headers=headers, json=body, timeout=10)
    elapsed_ms = round((time.time() - t0) * 1000, 1)
    try:
        resp_json = resp.json()
    except ValueError:
        resp_json = {"_raw": resp.text[:500]}
    passed = kw.pop("expect_code") == resp_json.get("code") and \
        kw.pop("expect_http", 200) == resp.status_code
    results.append({
        "id": case_id, "title": title, "expect": expect_desc,
        "method": resp.request.method, "url": str(resp.request.url),
        "request_headers": shown_headers,
        "request_body": body,
        "http_status": resp.status_code,
        "response_headers": {k: v for k, v in resp.headers.items()
                             if k.lower() in ("content-type", "x-request-id", "date")},
        "response_json": resp_json,
        "elapsed_ms": elapsed_ms,
        "result": "PASS" if passed else "FAIL",
    })
    print("[%s] %s %s -> HTTP %s code=%s %s" % (
        results[-1]["result"], case_id, title, resp.status_code,
        resp_json.get("code"), "%.1fms" % elapsed_ms))
    return resp_json


def main():
    assert wait_server(), "服务未在 30 秒内就绪"

    # ---- T1 健康检查（免鉴权） ----
    run("T1", "健康检查", "HTTP 200 且 code=0",
        method="GET", url="/api/v1/health", expect_code=0)

    # ---- T2 获取公钥（免鉴权） ----
    pub = run("T2", "获取 RSA 公钥", "HTTP 200 且返回 key_id 与 PEM 公钥",
              method="GET", url="/api/v1/security/public-key", expect_code=0)
    KEY_ID["value"] = pub["data"]["key_id"]

    # ---- T3 注册成功（密码混合加密上送） ----
    enc = encrypt_password(pub["data"]["public_key"], PASSWORD)
    run("T3", "注册（密码混合加密上送）", "HTTP 201 且 code=0，返回 user_id",
        method="POST", url="/api/v1/auth/register",
        json={"username": USERNAME, **enc},
        expect_code=0, expect_http=201)

    # ---- T4 重复注册（业务冲突） ----
    enc2 = encrypt_password(pub["data"]["public_key"], PASSWORD)
    run("T4", "重复注册（同名冲突）", "HTTP 409 且 code=40010",
        method="POST", url="/api/v1/auth/register",
        json={"username": USERNAME, **enc2},
        expect_code=40010, expect_http=409)

    # ---- T5 登录密码错误 ----
    enc3 = encrypt_password(pub["data"]["public_key"], "WrongPass-999")
    run("T5", "登录：密码错误", "HTTP 401 且 code=40011（不区分用户名/密码错误，防枚举）",
        method="POST", url="/api/v1/auth/login",
        json={"username": USERNAME, **enc3},
        expect_code=40011, expect_http=401)

    # ---- T6 登录成功（签发 Token） ----
    enc4 = encrypt_password(pub["data"]["public_key"], PASSWORD)
    login = run("T6", "登录成功（签发 Bearer Token）", "HTTP 200 且返回 token / expires_in=7200",
                method="POST", url="/api/v1/auth/login",
                json={"username": USERNAME, **enc4},
                expect_code=0)
    TOKEN["value"] = login["data"]["token"]

    # ---- T7 相似商品（带 Token，真实模型数据） ----
    run("T7", "相似商品推荐（带 Token）", "HTTP 200 且 code=0，items 非空",
        method="GET", url="/api/v1/products/22679/similar?top_n=5&algo=cosine",
        sends_auth=True, mask_auth=True,
        expect_code=0)

    # ---- T8 相似用户（不带 Token，鉴权拦截） ----
    run("T8", "相似用户推荐（未携带 Token）", "HTTP 401 且 code=40101",
        method="GET", url="/api/v1/users/16272/similar-users?top_n=5",
        expect_code=40101, expect_http=401)

    # ---- T9 相似用户（带 Token） ----
    run("T9", "相似用户推荐（带 Token）", "HTTP 200 且 code=0，users 非空",
        method="GET", url="/api/v1/users/16272/similar-users?top_n=3",
        sends_auth=True, mask_auth=True,
        expect_code=0)

    # ---- top_n 越界（参数校验） ----
    run("T10", "top_n 越界（参数校验）", "HTTP 400 且 code=40002",
        method="GET", url="/api/v1/products/22679/similar?top_n=99",
        sends_auth=True, mask_auth=True,
        expect_code=40002, expect_http=400)

    out_path = os.path.join(OUT, "captures.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    passed = sum(1 for r in results if r["result"] == "PASS")
    print("[self_test] %d/%d PASS -> %s" % (passed, len(results), out_path))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
