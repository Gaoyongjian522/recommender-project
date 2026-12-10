# -*- coding: utf-8 -*-
"""部署后功能自检：登录 -> 猜你喜欢 -> 分页 -> 看相似 -> 商品/用户详情 -> 行为上报"""
import json, urllib.request, urllib.parse, http.cookiejar, sys

BASE = "http://127.0.0.1:5000"
cj = http.cookiejar.CookieJar()
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
op.addheaders = [("User-Agent", "deploy-selftest/1.0")]

results = []


def check(name, cond, extra=""):
    results.append((name, bool(cond), extra))
    print(("[PASS] " if cond else "[FAIL] ") + name + ("  " + extra if extra else ""), flush=True)


def get(path):
    with op.open(BASE + path, timeout=60) as r:
        return r.status, r.read().decode("utf-8", "replace")


def api(path):
    st, body = get(path)
    return st, json.loads(body)


# 1. 静态页
st, body = get("/")
check("GET /  首页", st == 200 and len(body) > 200, "len=%d" % len(body))
st, body = get("/login")
check("GET /login 登录页（3 个账号卡片）", st == 200 and "user_a" in body and "user_b" in body)

# 2. 登录
data = urllib.parse.urlencode({"username": "user_a", "password": "demo123"}).encode()
with op.open(urllib.request.Request(BASE + "/login", data=data), timeout=60) as r:
    check("POST /login 登录 user_a", r.status == 200, "-> " + r.geturl())

# 3. 猜你喜欢页面
st, body = get("/guess")
check("GET /guess 猜你喜欢页面", st == 200 and len(body) > 500, "len=%d" % len(body))

# 4. 分页接口
st, feed = api("/api/feed?page=1")
d = feed.get("data", {})
items = d.get("items", [])
check("GET /api/feed?page=1 个性化推荐流", st == 200 and feed.get("code") == 0 and len(items) > 0,
      "page=%s page_size=%s total=%s has_more=%s" % (d.get("page"), d.get("page_size"),
                                                     d.get("total"), d.get("has_more")))
print("    样例:", " | ".join("%s(%s)" % (i["name_cn"], i["code"]) for i in items[:4]), flush=True)

st, feed2 = api("/api/feed?page=2")
check("GET /api/feed?page=2 分页加载",
      st == 200 and feed2.get("data", {}).get("page") == 2 and len(feed2["data"]["items"]) > 0,
      "items=%d" % len(feed2["data"]["items"]))

# 5. 三账号推荐流各不相同
def feed_codes(u):
    c = http.cookiejar.CookieJar()
    o = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(c))
    o.open(urllib.request.Request(BASE + "/login",
            data=urllib.parse.urlencode({"username": u, "password": "demo123"}).encode()), timeout=60)
    j = json.loads(o.open(BASE + "/api/feed?page=1", timeout=60).read().decode("utf-8"))
    return [i["code"] for i in j["data"]["items"]]

fa, fb, fc = feed_codes("user_a"), feed_codes("user_b"), feed_codes("user_c")
check("3 个演示账号推荐流互不相同（多用户个性化）", fa != fb and fb != fc and fa != fc,
      "a=%d b=%d c=%d 项且存在差异" % (len(fa), len(fb), len(fc)))

# 6. 实时插入接口
code = items[1]["code"] if len(items) > 1 else items[0]["code"]
st, sim = api("/api/similar/" + urllib.parse.quote(code))
sitems = sim.get("data", {}).get("items", [])
check("GET /api/similar/%s 看相似（实时插入）" % code, st == 200 and len(sitems) > 0,
      "返回 %d 个相似商品" % len(sitems))
if sitems:
    print("    样例:", " | ".join("%s(%s)" % (i.get("name_cn"), i.get("code")) for i in sitems[:3]),
          flush=True)

# 7. 详情页
st, body = get("/product/" + urllib.parse.quote(code))
check("GET /product/%s 商品详情页" % code, st == 200 and len(body) > 500)
st, body = get("/user/16272")
check("GET /user/16272 用户详情页", st == 200 and len(body) > 500)

# 8. 行为上报
payload = json.dumps({"type": "click", "StockCode": code, "page": 1}).encode()
req = urllib.request.Request(BASE + "/api/behavior", data=payload,
                            headers={"Content-Type": "application/json"})
with op.open(req, timeout=60) as r:
    st, body = r.status, r.read().decode("utf-8", "replace")
check("POST /api/behavior 点击行为落盘", st == 200 and '"code":0' in body.replace(" ", ""),
      body.strip()[:100])

ok = sum(1 for _, c, _ in results if c)
print("\n==== 自检汇总: %d/%d 通过 ====" % (ok, len(results)), flush=True)
for n, c, e in results:
    if not c:
        print("  未通过:", n, e, flush=True)
sys.exit(0 if ok == len(results) else 1)
