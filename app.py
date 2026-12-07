# app.py —— 本地智能助手：问答 + 图片识别（Ollama + FastAPI）
# 启动： python app.py      然后打开 http://127.0.0.1:8100
import asyncio
import base64
import json
import os
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent
OLLAMA = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

VISION_MODEL = os.getenv("VISION_MODEL", "qwen2.5vl:7b")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:7b")
REASON_MODEL = os.getenv("REASON_MODEL", "deepseek-r1:7b")

# Ollama 默认上下文只有 4096，一张图片很容易顶满，这里统一调大
NUM_CTX = int(os.getenv("NUM_CTX", "16384"))

# 自动选模型时的推理类关键词
REASON_HINTS = ("为什么", "分析", "推理", "证明", "推导", "算法", "计算", "对比", "优缺点", "方案", "步骤")

# 命中这些词说明需要"查事实"，本地模型知识停在训练时点，必须联网
SEARCH_HINTS = (
    "查", "搜", "最新", "现在", "今天", "今年", "当前", "目前", "价格", "多少钱", "报价",
    "配置", "参数", "发布", "上市", "新闻", "官网", "行情", "汇率", "天气", "股价",
    "几号", "几点", "进展", "是谁", "哪一年", "型号", "版本",
)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

SYSTEM_PROMPT = (
    "你是一个可靠的中文助手。回答要准确、简洁、有条理；"
    "不确定就说不确定，不要编造事实。涉及代码时给出可直接运行的完整片段。"
    "遇到缩写或术语有多种含义时，优先按 AI、编程、开发工具语境理解，并简要说明你采用的口径。"
    "常见缩写按以下口径理解：MCP=Model Context Protocol（模型上下文协议，不是微软认证）；"
    "RAG=检索增强生成；SSE=Server-Sent Events；OD=外包派遣岗位；"
    "CI/CD=持续集成与持续交付；ORM、SDK、CRUD、JWT 按编程通用含义理解。"
)

app = FastAPI(title="智能助手")

# ---------------- 记忆库 ----------------
DB_PATH = BASE / "memory.db"
MEMORY_BUDGET = 1200        # 注入提示词的记忆字符上限，防止把上下文挤爆
MAX_INJECT = 12             # 最多注入几条


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=5)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS memories("
        " id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " content TEXT NOT NULL,"
        " kind TEXT DEFAULT 'auto',"
        " hits INTEGER DEFAULT 0,"
        " created REAL,"
        " used REAL)"
    )
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_mem ON memories(content)")
    conn.commit()
    return conn


def _norm_text(s: str) -> str:
    return re.sub(r"[，。！？、,.!?；;：:\s]", "", s or "")


def _similar(a: str, b: str, thr: float = 0.75) -> bool:
    """字集合 Jaccard + 包含关系，"用户从事运维工作"和"用户的职业是运维"要算重复。"""
    a, b = _norm_text(a), _norm_text(b)
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) >= thr


def mem_add(content: str, kind: str = "auto") -> bool:
    content = re.sub(r"\s+", " ", (content or "")).strip(" -·。")
    if len(content) < 4 or len(content) > 200:
        return False
    conn = _db()
    try:
        for (old,) in conn.execute("SELECT content FROM memories"):
            if _similar(old, content):
                return False
        conn.execute(
            "INSERT OR IGNORE INTO memories(content, kind, created, used) VALUES(?,?,?,?)",
            (content, kind, time.time(), 0),
        )
        conn.commit()
        return True
    finally:
        conn.close()


def mem_list() -> list[dict]:
    conn = _db()
    try:
        rows = conn.execute(
            "SELECT id, content, kind, hits, created FROM memories ORDER BY id DESC"
        ).fetchall()
    finally:
        conn.close()
    return [
        {"id": r[0], "content": r[1], "kind": r[2], "hits": r[3],
         "created": time.strftime("%Y-%m-%d %H:%M", time.localtime(r[4] or 0))}
        for r in rows
    ]


def mem_del(mid: int) -> None:
    conn = _db()
    try:
        conn.execute("DELETE FROM memories WHERE id=?", (mid,))
        conn.commit()
    finally:
        conn.close()


def _bigrams(s: str) -> set[str]:
    s = re.sub(r"[^\w\u4e00-\u9fa5]", "", s or "")
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) > 1 else {s}


def mem_pick(query: str) -> list[str]:
    """没有向量库，用字/词重合度粗排。记忆一般只有几十条，按相关度排完整批注入即可，
    不做"不相关就丢掉"——问"我平时用什么编辑器"和"用户用 VS Code"在字面上几乎没有交集。"""
    items = mem_list()
    if not items:
        return []
    q2 = _bigrams(query)
    q1 = set(re.sub(r"[^\w\u4e00-\u9fa5]", "", query or ""))
    scored = []
    for m in items:
        c = m["content"]
        score = len(q2 & _bigrams(c)) * 2 + len(q1 & set(c)) * 0.4 + m["hits"] * 0.1
        scored.append((score, m))
    scored.sort(key=lambda x: (-x[0], -x[1]["id"]))

    picked, used = [], 0
    for _, m in scored:
        if used + len(m["content"]) > MEMORY_BUDGET:
            continue
        picked.append(m["content"])
        used += len(m["content"])
        if len(picked) >= MAX_INJECT:
            break
    return picked


EXTRACT_PROMPT = (
    "从下面这轮对话里提取【值得长期记住的关于用户的事实】。"
    "只提取稳定的信息：身份、职业、所在地、设备、偏好、正在做的项目、长期目标。"
    "不要提取：临时问题、一次性的时间安排、助手说的话、隐私敏感信息（密码、证件号、手机号）。"
    "每条一句话，中文，不超过 40 字，主语用“用户”。"
    "只输出 JSON 数组，例如 [\"用户做后端开发\",\"用户用 VS Code\"]；没有可记的就输出 []。"
)


async def extract_memories(turns: list[dict]) -> None:
    """回答结束后在后台抽记忆，不影响前端响应速度。"""
    try:
        text = "\n".join(f"{t['role']}: {t['content'][:600]}" for t in turns[-4:] if t.get("content"))
        if len(text) < 20:
            return
        known = [m["content"] for m in mem_list()[:30]]
        sys_prompt = EXTRACT_PROMPT
        if known:
            # 字面去重挡不住"用户的职业是运维"↔"用户从事运维工作"，让模型自己避开同义条目
            sys_prompt += "\n已有记忆（不要重复输出意思相同或相近的条目）：\n" + "\n".join("- " + k for k in known)
        llm = make_llm(CHAT_MODEL, 0)
        res = await llm.ainvoke([
            SystemMessage(content=sys_prompt),
            HumanMessage(content=text),
        ])
        raw = res.content if isinstance(res.content, str) else str(res.content)
        m = re.search(r"\[[\s\S]*\]", raw)
        if not m:
            return
        for item in json.loads(m.group(0)):
            if isinstance(item, str):
                mem_add(item, "auto")
    except Exception:  # noqa: BLE001
        pass


class Msg(BaseModel):
    role: str
    content: str
    images: list[str] = []   # data URL 或纯 base64


class ChatIn(BaseModel):
    messages: list[Msg]
    model: str = "auto"
    web: str = "auto"   # auto=命中关键词才搜 / on=每次搜 / off=不搜
    memory: bool = True  # 是否带上长期记忆


def _get(url: str, timeout: int = 8) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": UA,
            "Accept-Language": "zh-CN,zh;q=0.9",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        charset = r.headers.get_content_charset() or "utf-8"
    try:
        return raw.decode(charset, "ignore")
    except LookupError:
        return raw.decode("utf-8", "ignore")


def _plain(html: str) -> str:
    """粗暴去标签，够用即可：去掉脚本样式、块级标签转换行、压缩空白。"""
    html = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?i)<(br|/p|/div|/li|/h\d)[^>]*>", "\n", html)
    html = re.sub(r"(?s)<[^>]+>", "", html)
    html = (
        html.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<")
        .replace("&gt;", ">").replace("&quot;", '"').replace("&#39;", "'")
    )
    return re.sub(r"[ \t\u00a0]+", " ", html).strip()


def bing_search(query: str, n: int = 5) -> list[dict]:
    """抓必应中文结果。返回 [{title,url,snippet}]"""
    qs = urllib.parse.quote(query)
    html = ""
    for host in ("https://cn.bing.com/search?q=", "https://www.bing.com/search?q="):
        try:
            html = _get(host + qs + "&setlang=zh-CN&ensearch=0", timeout=9)
            if 'class="b_algo"' in html:
                break
        except Exception:  # noqa: BLE001
            continue
    if 'class="b_algo"' not in html:
        return []

    out, seen = [], set()
    for block in re.split(r'<li class="b_algo"', html)[1:]:
        block = block[:20000]
        h2 = re.search(r"<h2[^>]*>(.*?)</h2>", block, re.S)
        if not h2:
            continue
        a = re.search(r'<a[^>]*href="(https?://[^"]+)"[^>]*>(.*?)</a>', h2.group(1), re.S)
        if not a:
            continue
        link, title = a.group(1), _plain(a.group(2))
        if not title or link in seen or "bing.com" in link:
            continue
        seen.add(link)
        p = re.search(r"<p[^>]*>(.*?)</p>", block[h2.end(): h2.end() + 4000], re.S)
        snippet = _plain(p.group(1))[:420] if p else ""
        out.append({"title": title, "url": link, "snippet": snippet})
        if len(out) >= n:
            break
    return out


def so_search(query: str, n: int = 5) -> list[dict]:
    """360 搜索（so.com）。百度/搜狗会直接甩验证码页面，360 目前还能抓。"""
    html = _get("https://www.so.com/s?q=" + urllib.parse.quote(query), timeout=9)
    if "res-list" not in html:
        return []
    out, seen = [], set()
    for block in re.split(r'<li class="res-list', html)[1:]:
        block = block[:12000]
        h3 = re.search(r"<h3[^>]*>(.*?)</h3>", block, re.S)
        if not h3:
            continue
        a = re.search(r'<a[^>]*href="(https?://[^"]+)"[^>]*>(.*?)</a>', h3.group(1), re.S)
        if not a:
            continue
        link, title = a.group(1), _plain(a.group(2))
        if not title or link in seen:
            continue
        seen.add(link)
        d = re.search(r'class="res-desc[^"]*"[^>]*>(.*?)</p>', block, re.S) or re.search(
            r'class="res-desc[^"]*"[^>]*>(.*?)</div>', block, re.S
        )
        snippet = _plain(d.group(1))[:420] if d else ""
        out.append({"title": title, "url": link, "snippet": snippet})
        if len(out) >= n:
            break
    return out


def baidu_search(query: str, n: int = 5) -> list[dict]:
    """百度直连会被"百度安全验证"拦下，必须带浏览器里的真实 cookie。
    把浏览器请求头里的 Cookie 整串放进环境变量 BAIDU_COOKIE 才能用。"""
    cookie = os.getenv("BAIDU_COOKIE", "").strip()
    if not cookie:
        return []
    url = "https://www.baidu.com/s?wd=" + urllib.parse.quote(query) + "&rn=10"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9", "Cookie": cookie,
                 "Referer": "https://www.baidu.com/"},
    )
    try:
        with urllib.request.urlopen(req, timeout=9) as r:
            html = r.read().decode("utf-8", "ignore")
    except Exception:  # noqa: BLE001
        return []
    if "安全验证" in html or "wappass" in html:
        return []

    out, seen = [], set()
    for block in re.split(r'<div[^>]*class="result[^"]*c-container', html)[1:]:
        block = block[:12000]
        h3 = re.search(r"<h3[^>]*>(.*?)</h3>", block, re.S)
        if not h3:
            continue
        a = re.search(r'<a[^>]*href="(https?://[^"]+)"[^>]*>(.*?)</a>', h3.group(1), re.S)
        if not a:
            continue
        link, title = a.group(1), _plain(a.group(2))
        if not title or link in seen:
            continue
        seen.add(link)
        p = re.search(r'class="[^"]*content-right[^"]*"[^>]*>(.*?)</', block, re.S) or re.search(
            r"<span[^>]*>(.*?)</span>", block, re.S
        )
        snippet = _plain(p.group(1))[:420] if p else ""
        out.append({"title": title, "url": link, "snippet": snippet})
        if len(out) >= n:
            break
    return out


def search_all(query: str, n: int = 5) -> list[dict]:
    """多引擎取并集：百度（配了 cookie 才生效）+ 必应 + 360。"""
    merged, seen = [], set()
    for fn in (baidu_search, bing_search, so_search):
        try:
            hits = fn(query, n)
        except Exception:  # noqa: BLE001
            hits = []
        for r in hits:
            key = r["url"].split("?")[0]
            if key in seen:
                continue
            seen.add(key)
            merged.append(r)
    return merged[: n + 3]


def fetch_page(url: str, limit: int = 2200) -> str:
    """取正文前若干字，用于补充摘要里没有的细节（如参数表）。"""
    try:
        return _plain(_get(url, timeout=7))[:limit]
    except Exception:  # noqa: BLE001
        return ""


def need_search(text: str, has_img: bool, mode: str) -> bool:
    if mode == "off" or has_img:
        return False
    text = (text or "").strip()
    if len(text) < 3:
        return False
    if mode == "on":
        return True
    return any(k in text for k in SEARCH_HINTS)


def clean_query(text: str) -> str:
    """把"帮我查一下一加13的配置"洗成"一加13 配置"，否则搜索引擎会去查"帮"这个字。"""
    q = (text or "").strip()
    q = re.sub(r"^[请麻烦]*(你|您)?(帮|给)(我|俺)?", "", q)
    q = re.sub(r"^(能不能|可以|可否|麻烦|请)?(帮我|给我)?", "", q)
    q = re.sub(r"^(查一下|查查|查下|查询|搜一下|搜搜|搜索|搜下|找一下|找找|看看|看一下|告诉我|问一下|了解下)", "", q)
    q = re.sub(r"^(查|搜|找|看|问)", "", q)
    q = re.sub(r"(吗|呢|啊|呀|吧)?[？?。!！\s]*$", "", q)
    q = q.strip(" ，,：:的")
    # "一加13的配置" 里的"的"会让必应切词成"一"，换成空格再搜就正常了
    q = re.sub(r"[的了吗]\s*", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q or (text or "").strip()


def weather_lookup(text: str) -> dict | None:
    """天气走 wttr.in（免费无 key），比通用搜索准得多。"""
    if "天气" not in text:
        return None
    city = re.sub(r"(今天|明天|后天|现在|当前|的|天气|预报|怎么样|如何|咋样|多少|吗|呢|啊|呀|[？?。!！\s]|查|搜|看看|一下)+", " ", text).strip()
    city = re.sub(r"\s+", " ", city).strip() or os.getenv("DEFAULT_CITY", "北京")
    try:
        fmt = "%l: %c %t (体感 %f) %w 湿度 %h 降水 %p"
        url = (
            "https://wttr.in/" + urllib.parse.quote(city)
            + "?format=" + urllib.parse.quote(fmt, safe="") + "&lang=zh"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "curl"})
        with urllib.request.urlopen(req, timeout=8) as r:
            txt = r.read().decode("utf-8", "ignore").strip()
    except Exception:  # noqa: BLE001
        return None
    if not txt or "Unknown location" in txt:
        return None
    return {
        "query": city,
        "results": [{"title": f"{city} 实时天气", "url": "https://wttr.in/" + urllib.parse.quote(city), "snippet": txt}],
        "pages": [],
    }


TAIL_WORDS = (
    "参数配置", "配置", "参数", "规格", "价格", "售价", "报价", "多少钱", "评测", "测评",
    "上市时间", "发布时间", "续航", "屏幕", "处理器", "重量", "尺寸", "评价", "怎么样",
)


def split_entity(q: str) -> str:
    """"一加15配置" -> "一加15"，用来做相关性校验和补搜。"""
    s = (q or "").strip()
    changed = True
    while changed:
        changed = False
        for w in TAIL_WORDS:
            if s.endswith(w) and len(s) > len(w):
                s = s[: -len(w)].strip(" 的")
                changed = True
                break
    return s or q


def _relevant(results: list[dict], key: str) -> list[dict]:
    """必应对生僻词会退化去查单字（"一加16"→"一"的百科），这类结果必须扔掉。"""
    k = re.sub(r"\s+", "", key or "").lower()
    if not k:
        return results
    toks = re.findall(r"[a-z]+|\d+", k)
    out = []
    for r in results:
        blob = re.sub(r"\s+", "", r["title"] + r["snippet"]).lower()
        if k in blob or (toks and all(t in blob for t in toks)):
            out.append(r)
    return out


def research(query: str) -> dict:
    """搜索 + 抓前两条网页正文。全程同步，调用方丢线程池。"""
    w = weather_lookup(query)
    if w:
        return w
    query = clean_query(query)
    entity = split_entity(query)

    # 首次按原句搜；结果太少就补搜"实体 + 参数"/纯实体，并做相关性过滤
    picked, seen = [], set()
    for attempt in (query, f"{entity} 参数", entity):
        try:
            hits = _relevant(search_all(attempt), entity)
        except Exception:  # noqa: BLE001
            hits = []
        for r in hits:
            if r["url"] not in seen:
                seen.add(r["url"])
                picked.append(r)
        if len(picked) >= 3:
            break

    results = picked[:5]
    pages = []
    # 摘要普遍很短，补两条正文能显著减少"只看到标题就瞎猜"
    for i, r in enumerate(results[:2], 1):
        body = fetch_page(r["url"])
        if len(body) > 120:
            pages.append({"n": i, "url": r["url"], "text": body})
    return {"query": query, "results": results, "pages": pages}


def build_context(web: dict) -> str:
    if not web.get("results"):
        return ""
    parts = [
        f"下面是刚刚联网检索到的资料（你没有任何其他实时信息源，事实性问题必须以此为准）。",
        f"检索词：{web['query']}",
    ]
    for i, r in enumerate(web["results"], 1):
        parts.append(f"[{i}] {r['title']}\n{r['url']}\n{r['snippet']}")
    for p in web.get("pages", []):
        parts.append(f"[{p['n']} 正文摘录]\n{p['text']}")
    parts.append(
        "要求：优先用上面的资料回答；资料与问题无关就直接说没查到，不要用旧知识编造。"
        "给出具体数字/型号/日期时，在句末用 [1] 这样的角标标注来源编号。"
    )
    return "\n\n".join(parts)


def is_vision_model(name: str) -> bool:
    low = name.lower()
    return name == VISION_MODEL or any(
        k in low for k in ("vl", "vision", "llava", "moondream", "gemma3", "minicpm-v")
    )


def pick_model(req: ChatIn) -> tuple[str, str]:
    """返回 (实际使用的模型, 给用户看的提示)"""
    has_img = any(m.images for m in req.messages)

    if req.model and req.model != "auto":
        if has_img and not is_vision_model(req.model):
            return VISION_MODEL, f"`{req.model}` 不支持图片，已自动改用 `{VISION_MODEL}`"
        return req.model, ""

    if has_img:
        return VISION_MODEL, ""
    last = req.messages[-1].content if req.messages else ""
    if any(k in last for k in REASON_HINTS):
        return REASON_MODEL, ""
    return CHAT_MODEL, ""


def to_lc(messages: list[Msg], no_think: bool = False, extra_sys: str = "",
          mem_block: str = "") -> list:
    """把前端消息转成 LangChain 消息；带图的转成多模态 content 列表。
    no_think=True 时给最后一条用户消息加上 /no_think（Qwen3 的软开关）。
    mem_block 会作为"紧贴问题"的系统消息插入，推理模型才不容易无视它。"""
    sys_text = SYSTEM_PROMPT + ("\n\n" + extra_sys if extra_sys else "")
    out = [SystemMessage(content=sys_text)]
    last_user = max((i for i, m in enumerate(messages) if m.role == "user"), default=-1)
    for i, m in enumerate(messages):
        suffix = " /no_think" if (no_think and i == last_user) else ""
        if m.role == "assistant":
            out.append(AIMessage(content=m.content))
            continue
        if m.images:
            parts = [{"type": "text", "text": (m.content or "请看这张图。") + suffix}]
            for img in m.images:
                url = img if img.startswith("data:") else f"data:image/png;base64,{img}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            out.append(HumanMessage(content=parts))
        else:
            out.append(HumanMessage(content=m.content + suffix))
    # 推理模型（deepseek-r1）对开头那大段系统提示不敏感，把档案紧贴问题再强调一次
    if mem_block:
        out.insert(len(out) - 1, SystemMessage(content=mem_block))
    return out


def wants_thinking(model: str) -> bool:
    low = model.lower()
    return "deepseek-r1" in low or "thinking" in low or "-r1" in low


def make_llm(model: str, temperature: float) -> ChatOllama:
    """统一构造模型。

    qwen3 系列默认开思考模式，会把正文全塞进 reasoning 字段，
    LangChain 侧读到的 content 就是空的 —— 所以除推理模型外一律关掉。
    """
    kwargs = dict(model=model, base_url=OLLAMA, temperature=temperature, num_ctx=NUM_CTX)
    if not wants_thinking(model):
        kwargs["reasoning"] = False
    return ChatOllama(**kwargs)


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse((BASE / "web" / "index.html").read_text(encoding="utf-8"))


@app.get("/api/models")
async def models():
    import urllib.request

    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=5) as r:
            names = [m["name"] for m in json.load(r)["models"]]
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"连不上 Ollama：{e}"}, status_code=503)
    return {"all": names, "vision": VISION_MODEL, "chat": CHAT_MODEL, "reason": REASON_MODEL}


@app.post("/api/chat")
async def chat(req: ChatIn):
    if not req.messages:
        return JSONResponse({"error": "消息为空"}, status_code=400)

    model, notice = pick_model(req)
    llm = make_llm(model, 0.3)
    # qwen3 系列会先想几万字再回答，容易把 token 全耗在思考上、正文为空。
    # /no_think 是官方软开关，实测把思考量从 3.8 万字降到 1500 字、10 秒内出正文。
    no_think = "qwen3" in model.lower()
    last_text = req.messages[-1].content if req.messages else ""
    has_img = any(m.images for m in req.messages)
    do_search = need_search(last_text, has_img, req.web)

    async def stream():
        yield f"data: {json.dumps({'model': model, 'notice': notice}, ensure_ascii=False)}\n\n"

        sys_parts = []
        mem_block = ""
        if req.memory:
            mems = mem_pick(last_text)
            if mems:
                body = "\n".join("- " + m for m in mems)
                if wants_thinking(model):
                    # deepseek-r1 的思路链会盖过开头的系统提示，档案得贴着问题再强调一遍
                    mem_block = (
                        "【用户档案 · 必须遵守】以下是该用户的已知事实。"
                        "凡是回答涉及这些内容，一律以此为准，不得回答“不知道”“你没有提供”，"
                        "也不要在回答里复述档案原文：\n" + body
                    )
                else:
                    sys_parts.append(
                        "【关于用户的长期记忆】\n" + body
                        + "\n（只在相关时自然使用，不要生硬复述，也不要主动说“根据我的记忆”。）"
                    )
        if do_search:
            yield f"data: {json.dumps({'status': '正在联网检索…'}, ensure_ascii=False)}\n\n"
            try:
                web = await asyncio.to_thread(research, last_text)
            except Exception as e:  # noqa: BLE001
                web = {"query": last_text, "results": [], "pages": [], "error": str(e)}
            if web.get("results"):
                yield f"data: {json.dumps({'search': {'query': web['query'], 'results': web['results']}}, ensure_ascii=False)}\n\n"
                sys_parts.append(build_context(web))
            else:
                yield f"data: {json.dumps({'status': '没搜到结果，改用本地知识回答'}, ensure_ascii=False)}\n\n"

        extra_sys = "\n\n".join(sys_parts)
        lc_msgs = to_lc(req.messages, no_think=no_think, extra_sys=extra_sys, mem_block=mem_block)
        produced = False
        answer = []
        try:
            async for chunk in llm.astream(lc_msgs):
                text = chunk.content
                if not text:
                    continue
                if isinstance(text, list):  # 个别版本返回分段 content
                    text = "".join(p.get("text", "") for p in chunk.content if isinstance(p, dict))
                if text:
                    produced = True
                    answer.append(text)
                    yield f"data: {json.dumps({'delta': text}, ensure_ascii=False)}\n\n"

            # 兜底：一个字都没吐出来时，再强制关思考重跑一次
            if not produced:
                retry = await llm.ainvoke(to_lc(req.messages, no_think=True, extra_sys=extra_sys, mem_block=mem_block))
                text = retry.content if isinstance(retry.content, str) else str(retry.content)
                if text:
                    answer.append(text)
                    yield f"data: {json.dumps({'delta': text}, ensure_ascii=False)}\n\n"
                else:
                    yield f"data: {json.dumps({'error': '模型没有返回内容，换张图或点「新对话」再试一次。'}, ensure_ascii=False)}\n\n"
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "context size" in msg or "context length" in msg:
                msg = (
                    f"上下文超限（当前上限 {NUM_CTX} tokens）。这张图太大或对话太长了："
                    "点右上角「新对话」重置，或把图裁小一点再发。"
                )
            yield f"data: {json.dumps({'error': msg}, ensure_ascii=False)}\n\n"
        finally:
            # 后台抽记忆，不影响前端收尾
            if req.memory and answer and not has_img:
                asyncio.create_task(extract_memories([
                    {"role": "user", "content": last_text},
                    {"role": "assistant", "content": "".join(answer)},
                ]))
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class MemIn(BaseModel):
    content: str


@app.get("/api/memories")
async def memories():
    return {"items": mem_list(), "db": str(DB_PATH.name)}


@app.post("/api/memories")
async def memory_add(req: MemIn):
    ok = mem_add(req.content, "manual")
    if not ok:
        return JSONResponse({"error": "内容太短/太长，或者已经记过了"}, status_code=400)
    return {"ok": True, "items": mem_list()}


@app.delete("/api/memories/{mid}")
async def memory_del(mid: int):
    mem_del(mid)
    return {"ok": True, "items": mem_list()}


@app.post("/api/ocr")
async def ocr(req: ChatIn):
    """纯识图：固定用视觉模型，抽文字/描述内容"""
    if not req.messages or not req.messages[-1].images:
        return JSONResponse({"error": "没有传入图片"}, status_code=400)
    llm = make_llm(VISION_MODEL, 0)
    res = await llm.ainvoke(to_lc(req.messages, no_think="qwen3" in VISION_MODEL.lower()))
    return {"text": res.content if isinstance(res.content, str) else str(res.content)}


if __name__ == "__main__":
    print("智能助手： http://127.0.0.1:8100")
    uvicorn.run(app, host="127.0.0.1", port=8100, log_level="warning")