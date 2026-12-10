# -*- coding: utf-8 -*-
"""
安全工具模块
============
为 API 服务提供三类安全能力（全部基于标准算法，无自研密码学）：

1. 敏感字段混合加密（RSA-OAEP + AES-256-GCM）
   - 客户端先向服务端取 RSA 公钥（GET /security/public-key）
   - 客户端生成一次性 AES-256 密钥 + 12 字节 nonce，用 AES-GCM 加密敏感字段（如密码）
   - 再用 RSA-OAEP 加密这把 AES 密钥，一并随请求上送
   - 服务端用 RSA 私钥解出 AES 密钥，再解出敏感字段
   -> 解决"明文密码不能直接上送"的问题；TLS 之外再加一层应用层防护

2. 口令存储散列（PBKDF2-HMAC-SHA256）
   - 数据库不存明文/可逆密文，只存「随机盐 + 散列」
   - 迭代次数取 OWASP 2023 建议（SHA256 对应 600,000 次）

3. 访问凭证 Token（HMAC-SHA256 签名，JWT 思路的简化实现）
   - payload 明文可读但不可篡改（签名保护），携带过期时间
"""
import base64
import hashlib
import hmac
import json
import os
import time

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding as asym_padding
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# ----------------------------------------------------------------------
# 算法参数（文档《二、安全加密》与此处实现一一对应）
# ----------------------------------------------------------------------
RSA_KEY_BITS = 2048                 # RSA 密钥长度
RSA_PUBLIC_KEY_TTL = 24 * 3600      # 公钥轮换周期：24 小时
PBKDF2_ITERATIONS = 600_000         # OWASP 2023 对 PBKDF2-HMAC-SHA256 的建议值
PBKDF2_SALT_BITS = 128              # 盐长度 16 字节
AES_KEY_BITS = 256                  # 会话密钥长度
TOKEN_TTL_SECONDS = 7200            # Token 有效期 2 小时


class SensitiveDecryptError(Exception):
    """敏感字段解密失败（密钥过期 / 密文损坏 / 参数缺失），映射错误码 40012。"""


class KeyPairManager:
    """RSA 密钥对管理。

    开发环境：启动时内存生成，私钥不出进程；
    生产环境：私钥托管 KMS/HSM，按 key_id 轮换（此处保留同样接口）。
    """

    def __init__(self):
        self._private_key = rsa.generate_private_key(
            public_exponent=65537, key_size=RSA_KEY_BITS)
        pub_der = self._private_key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo)
        self.public_pem = pub_der.decode("ascii")
        # key_id = 公钥指纹前 12 位，便于客户端声明"用的是哪把公钥"
        self.key_id = "rsa-" + hashlib.sha256(pub_der).hexdigest()[:12]
        self.created_at = time.time()
        self.expires_at = self.created_at + RSA_PUBLIC_KEY_TTL

    # ---- 服务端侧：解开客户端上送的 AES 会话密钥 ----
    def unwrap_aes_key(self, enc_key_b64: str) -> bytes:
        """RSA-OAEP(SHA-256) 解密客户端加密的 AES 密钥。"""
        try:
            return self._private_key.decrypt(
                base64.b64decode(enc_key_b64),
                asym_padding.OAEP(
                    mgf=asym_padding.MGF1(algorithm=hashes.SHA256()),
                    algorithm=hashes.SHA256(),
                    label=None))
        except Exception as exc:            # 密钥不匹配 / 密文损坏
            raise SensitiveDecryptError("AES 会话密钥解密失败: %s" % exc)

    # ---- 对外信息：随 /security/public-key 下发 ----
    def describe(self) -> dict:
        return {
            "key_id": self.key_id,
            "algorithm": "RSA-OAEP-SHA256",
            "key_bits": RSA_KEY_BITS,
            "public_key": self.public_pem,
            "created_at": _iso(self.created_at),
            "expires_at": _iso(self.expires_at),
        }


def decrypt_sensitive_field(keypair: KeyPairManager, body: dict, field: str) -> str:
    """解密请求体中的敏感字段。

    约定的请求体字段（见 API 文档 2.2 节）：
        enc_key        Base64( RSA-OAEP( AES-256 密钥 ) )
        nonce          Base64( 12 字节 GCM nonce )
        {field}_cipher Base64( AES-256-GCM( 字段明文 ) )
        key_id         客户端所用公钥的 key_id
    """
    if body.get("key_id") != keypair.key_id:
        raise SensitiveDecryptError("key_id 不匹配或公钥已轮换，请重新获取公钥")
    cipher_b64 = body.get(field + "_cipher")
    enc_key_b64 = body.get("enc_key")
    nonce_b64 = body.get("nonce")
    if not (cipher_b64 and enc_key_b64 and nonce_b64):
        raise SensitiveDecryptError("缺少加密三要素 enc_key / nonce / %s_cipher" % field)
    aes_key = keypair.unwrap_aes_key(enc_key_b64)
    try:
        plaintext = AESGCM(aes_key).decrypt(
            base64.b64decode(nonce_b64), base64.b64decode(cipher_b64), None)
    except Exception as exc:
        raise SensitiveDecryptError("AES-GCM 解密失败: %s" % exc)
    return plaintext.decode("utf-8")


def hash_password(password: str, salt: bytes = None):
    """PBKDF2-HMAC-SHA256 口令散列。返回 (salt_hex, hash_hex)，用于落库。"""
    salt = salt if salt is not None else os.urandom(PBKDF2_SALT_BITS // 8)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return salt.hex(), digest.hex()


def verify_password(password: str, salt_hex: str, hash_hex: str) -> bool:
    """校验口令：同盐同参数重算散列，常数时间比较防时序攻击。"""
    salt = bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return hmac.compare_digest(digest.hex(), hash_hex)


class TokenManager:
    """HMAC-SHA256 签名 Token（JWT 思路简化版：payload.signature）。"""

    def __init__(self, secret: bytes = None):
        # 开发环境进程内随机密钥；生产环境应来自 KMS/配置中心并支持轮换
        self._secret = secret or os.urandom(32)

    def issue(self, user_id: int, username: str) -> dict:
        """签发 Token，返回 {token, token_type, expires_in}。"""
        now = int(time.time())
        payload = {"uid": user_id, "sub": username, "iat": now, "exp": now + TOKEN_TTL_SECONDS}
        payload_b64 = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        sig_b64 = base64.urlsafe_b64encode(
            hmac.new(self._secret, payload_b64, hashlib.sha256).digest())
        return {
            "token": (payload_b64 + b"." + sig_b64).decode("ascii"),
            "token_type": "Bearer",
            "expires_in": TOKEN_TTL_SECONDS,
        }

    def verify(self, token: str):
        """校验 Token。返回 (payload, None) 或 (None, 失败原因)。"""
        try:
            payload_b64, sig_b64 = token.encode("ascii").split(b".")
        except (ValueError, UnicodeEncodeError):
            return None, "token 格式非法"
        expect_sig = hmac.new(self._secret, payload_b64, hashlib.sha256).digest()
        if not hmac.compare_digest(base64.urlsafe_b64encode(expect_sig), sig_b64):
            return None, "签名校验失败（token 被篡改）"
        try:
            payload = json.loads(base64.urlsafe_b64decode(payload_b64))
        except Exception:
            return None, "payload 解析失败"
        if int(payload.get("exp", 0)) < int(time.time()):
            return None, "token 已过期"
        return payload, None


def _iso(ts: float) -> str:
    """Unix 时间戳 -> ISO8601 字符串（东八区）。"""
    return time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime(ts))
