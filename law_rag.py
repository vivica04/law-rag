# -*- coding: utf-8 -*-
"""
law_rag.py — 한국 법령 조문·별표 검색 (RAG의 검색 단계)
═══════════════════════════════════════════════════════════════════════════
법제처 DRF Open API로 법령의 조문·부칙·별표를 수집해 색인하고,
자연어 질의에 대해 "근거 조문"을 출처(법령명·조문번호·시행일)와 함께 돌려준다.

【 설계 원칙 】
  · 판정하지 않는다. 점수 매기지 않는다. 법령을 해석하지 않는다.
    검색 결과는 "이 조문을 보라"는 포인터일 뿐이다.
  · 모르는 것은 모른다고 말한다. 없으면 빈 결과를 돌려준다.
  · 평가 숫자를 부풀리지 않는다 (아래 '측정' 참조).

【 실측으로 확정한 API 사실 (2026-12-24) 】
  · HTTPS + `type=JSON`을 쓴다.
  · 응답 구조: 법령 → {기본정보, 조문:{조문단위[]}, 부칙:{부칙단위[]},
    별표:{별표단위[]}, 개정문, 제개정이유}
  · 조문단위에는 조문별 `조문시행일자`가 따로 있다 — 판 전체의 시행일자보다
    정확하므로 날짜 필터는 이쪽을 쓴다.
  · ★ 별표 본문은 JSON 응답에 들어 있다: `별표단위[].별표내용` = list[list[str]].
    소방시설 설치 대상 기준은 전부 별표4에 있으므로, 별표를 색인하지 않으면
    이 도구는 성립하지 않는다. (XML 응답에는 별표 본문이 없다 — JSON을 쓸 것)

【 측정 (2026-12-24, 소방시설법 시행령 + 건축법 시행령 각 2개 판) 】
  조문·부칙만            → 설치 대상 질의를 전혀 못 찾음
  + 별표 통짜 색인       → Recall@5 62%  /  Top-1 12%   (조각 598개)
  + 별표 항목 단위 분할  → Recall@5 75%  /  Top-1 12%   (조각 748개)

  ⚠ 처음에는 Recall 100%가 나왔으나 가짜였다. 평가를 '질의어가 본문에
    포함되면 통과'로 짰기 때문이다 ("옥내소화전 설치 대상"의 1위가
    제8조 내진설계인데도 통과했다). 정답 조문을 지정하는 방식으로 교체했다.

【 의존성 】
  requests + numpy + 표준 라이브러리. 임베딩(선택)은 --embed로만 쓴다.

실행:
  cp .env.example .env   # LAW_API_OC 채우기 (law.go.kr Open API 신청 ID)
  pip install -r requirements.txt
  python3 law_rag.py
  python3 law_rag.py -q "창고 스프링클러 설치 기준"
  python3 law_rag.py --editions 3
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests

# ── 설정 ────────────────────────────────────────────────────────────────
# OC(Open API 신청 ID)는 코드에 넣지 않는다. .env 또는 환경변수로만 받는다.


def _load_dotenv(path: Path) -> None:
    """의존성 없는 최소 .env 로더. 이미 설정된 환경변수를 덮어쓰지 않는다."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(Path(__file__).resolve().parent / ".env")

LAW_API_OC = os.getenv("LAW_API_OC", "").strip()
LAW_SEARCH_URL = "https://www.law.go.kr/DRF/lawSearch.do"
LAW_SERVICE_URL = "https://www.law.go.kr/DRF/lawService.do"
HTTP_TIMEOUT = int(os.getenv("LAW_HTTP_TIMEOUT", "20"))
HTTP_RETRIES = int(os.getenv("LAW_HTTP_RETRIES", "3"))
REQUEST_INTERVAL_SEC = float(os.getenv("LAW_REQUEST_INTERVAL_SEC", "1.0"))


def require_oc() -> str:
    """OC가 없으면 조용히 실패하지 않고 무엇을 해야 하는지 알려준다."""
    if LAW_API_OC:
        return LAW_API_OC
    sys.exit(
        "\n🔴 LAW_API_OC가 설정되지 않았습니다.\n"
        "   1) https://open.law.go.kr 에서 Open API를 신청하고 ID를 받으세요\n"
        "   2) cp .env.example .env  후  LAW_API_OC=<발급받은ID> 를 채우세요\n"
        "   (또는  export LAW_API_OC=<발급받은ID>)\n"
        "   ⚠ 법제처는 신청 ID마다 호출 IP를 등록받습니다. "
        "네트워크가 바뀌면 다시 등록이 필요할 수 있습니다.\n"
    )

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
    HAS_ST = True
except Exception:
    HAS_ST = False


# ═══════════════════════════════════════════════════════════════════════════
# 1. 수집
# ═══════════════════════════════════════════════════════════════════════════

def _get_json(url: str, params: dict) -> tuple[dict | None, str | None]:
    """DRF 호출. 인증 실패는 200 + 에러 바디로 오므로 반드시 내용을 본다."""
    last = "unknown"
    for i in range(HTTP_RETRIES):
        try:
            r = requests.get(url, params={**params, "OC": LAW_API_OC},
                             timeout=HTTP_TIMEOUT)
            if r.status_code != 200:
                last = f"HTTP {r.status_code}"
            elif not r.content.strip():
                last = "빈 바디"
            else:
                try:
                    return r.json(), None
                except ValueError:
                    # 인증 실패 시 JSON이 아니라 XML/HTML이 온다 — 원문을 그대로 보여준다
                    return None, f"JSON 아님(OC 인증 의심): {r.text[:160]}"
        except requests.RequestException as e:
            last = f"{e.__class__.__name__}"
        time.sleep(REQUEST_INTERVAL_SEC * (i + 1))
    return None, last


def list_editions(law_name: str) -> tuple[list[dict], str | None]:
    """연혁 목록 → 각 판의 시행일자·공포번호·법령일련번호(MST)."""
    data, err = _get_json(LAW_SEARCH_URL, {
        "target": "eflaw", "type": "JSON", "query": law_name,
        "display": "100", "search": "1",
    })
    if data is None:
        return [], err
    items = (data.get("LawSearch") or {}).get("law") or []
    if isinstance(items, dict):
        items = [items]

    def norm(s): return str(s or "").replace(" ", "").replace("ㆍ", "·")
    target = norm(law_name)

    out = []
    for it in items:
        if norm(it.get("법령명한글")) != target:   # 부분 일치 오채택 방지
            continue
        mst = str(it.get("법령일련번호") or "").strip()
        if mst:
            out.append({
                "MST": mst,
                "법령명": it.get("법령명한글") or law_name,
                "시행일자": str(it.get("시행일자") or ""),
                "공포번호": str(it.get("공포번호") or ""),
                "현행연혁코드": it.get("현행연혁코드") or "",
            })
    out.sort(key=lambda d: d["시행일자"], reverse=True)
    return out, (None if out else "법령명 완전일치 0건")


def fetch_edition(mst: str) -> tuple[dict | None, str | None]:
    data, err = _get_json(LAW_SERVICE_URL,
                          {"target": "law", "MST": mst, "type": "JSON"})
    if data is None:
        return None, err
    return data.get("법령") or data, None


# ═══════════════════════════════════════════════════════════════════════════
# 2. 청킹 — 조문 단위. 법령은 자연 경계가 이미 있다
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Chunk:
    """색인 단위. 출처를 반드시 들고 다닌다 — 출처 없는 조각은 쓰지 않는다."""
    doc_id: str
    law_name: str
    enforce_date: str          # 그 조문이 실제로 시행된 날 (날짜 필터의 근거)
    promulgation_no: str
    kind: str                  # '조문' | '부칙' | '별표'
    article_no: str
    title: str
    text: str
    tokens: list[str] = field(default_factory=list)

    @property
    def citation(self) -> str:
        h = self.law_name + (f" {self.article_no}" if self.article_no else "")
        if self.title:
            h += f"({self.title})"
        if self.kind == "부칙":
            h += " 부칙"
        return f"{h} [시행 {self.enforce_date or '?'} · 공포 {self.promulgation_no or '?'}호]"


def _collect(node) -> list[str]:
    """항 → 호 → 목을 순서대로 평탄화한다."""
    out: list[str] = []
    if isinstance(node, dict):
        for key in ("조문내용", "항내용", "호내용", "목내용", "부칙내용"):
            v = node.get(key)
            if isinstance(v, str) and v.strip():
                out.append(v.strip())
            elif isinstance(v, list):
                out += [x.strip() for x in v if isinstance(x, str) and x.strip()]
        for key in ("항", "호", "목"):
            sub = node.get(key)
            if isinstance(sub, dict):
                sub = [sub]
            if isinstance(sub, list):
                for s in sub:
                    out += _collect(s)
    elif isinstance(node, list):
        for s in node:
            out += _collect(s)
    elif isinstance(node, str) and node.strip():
        out.append(node.strip())
    return out


def chunk_edition(law: dict, meta: dict) -> list[Chunk]:
    info = law.get("기본정보") or {}
    base = dict(
        law_name=str(info.get("법령명_한글") or info.get("법령명한글") or meta["법령명"]),
        promulgation_no=str(info.get("공포번호") or meta["공포번호"]),
    )
    ed_date = meta["시행일자"]
    chunks: list[Chunk] = []

    units = ((law.get("조문") or {}).get("조문단위")) or []
    if isinstance(units, dict):
        units = [units]
    for u in units:
        no = str(u.get("조문번호") or "").strip()
        branch = str(u.get("조문가지번호") or "").strip()
        if not no:
            continue
        art = f"제{no}조" + (f"의{branch}" if branch and branch != "0" else "")
        body = "\n".join(_collect(u))
        if not body.strip():
            continue
        chunks.append(Chunk(
            doc_id=f"{meta['MST']}:{art}", kind="조문", article_no=art,
            title=str(u.get("조문제목") or "").strip(),
            # ★ 조문별 시행일자가 따로 있다 — 판 전체 시행일보다 정확하다
            enforce_date=str(u.get("조문시행일자") or ed_date).strip(),
            text=body, **base,
        ))

    bchs = ((law.get("부칙") or {}).get("부칙단위")) or []
    if isinstance(bchs, dict):
        bchs = [bchs]
    for i, b in enumerate(bchs):
        body = "\n".join(_collect(b))
        if not body.strip():
            continue
        no = str(b.get("부칙공포번호") or "").strip()
        chunks.append(Chunk(
            doc_id=f"{meta['MST']}:부칙{no or i}", kind="부칙", article_no="",
            title=f"제{no}호" if no else "", enforce_date=ed_date,
            text=body, **base,
        ))

    # ★★ 별표 — 설치 대상 기준이 전부 여기 있다. 빠지면 도구가 성립하지 않는다
    tbls = ((law.get("별표") or {}).get("별표단위")) or []
    if isinstance(tbls, dict):
        tbls = [tbls]
    for t in tbls:
        lines = _flatten_str(t.get("별표내용"))
        if not lines:
            continue
        no = str(t.get("별표번호") or "").lstrip("0") or "?"
        branch = str(t.get("별표가지번호") or "").strip().lstrip("0")
        label = f"[별표 {no}" + (f"의{branch}" if branch else "") + "]"
        title = str(t.get("별표제목") or "").strip()
        # 🔴 별표는 통째로 넣으면 안 된다 — 별표4는 수만 자라 BM25가 희석된다.
        #    2026-12-24 실측: 통짜 색인 시 Recall@5 62% / Top-1 12%.
        #    항목 경계에서 잘라 part로 나눈다.
        for pi, part in enumerate(_split_table(lines), start=1):
            chunks.append(Chunk(
                doc_id=f"{meta['MST']}:별표{no}{branch}#{pi}", kind="별표",
                article_no=label, title=f"{title} ({pi}부)" if pi > 1 else title,
                enforce_date=ed_date, text=part, **base,
            ))
    return chunks


# 별표 항목 경계: '1.' '가.' '1)' '가)' '제1호' 등으로 시작하는 줄
_ITEM = re.compile(r"^\s*(?:\d+\s*[.)]|[가-힣]\s*[.)]|제\s*\d+\s*[조항호])")


def _split_table(lines: list[str], target: int = 700, hard: int = 1600) -> list[str]:
    """
    별표 본문을 항목 단위로 쪼갠다.
    target를 넘긴 뒤 다음 항목 경계가 나오면 끊는다. 경계가 없으면 hard에서 강제로 끊는다.
    ⚠ 완벽한 구조 파싱이 아니다. '가목 하나 = 조각 하나'를 보장하지 않는다.
    """
    parts: list[str] = []
    buf: list[str] = []
    size = 0
    for ln in lines:
        at_boundary = bool(_ITEM.match(ln))
        if buf and ((size >= target and at_boundary) or size >= hard):
            parts.append("\n".join(buf))
            buf, size = [], 0
        buf.append(ln)
        size += len(ln) + 1
    if buf:
        parts.append("\n".join(buf))
    return [p for p in parts if p.strip()]


def _flatten_str(node) -> list[str]:
    """별표내용은 list[list[str]] 형태로 온다. 중첩을 평탄화한다."""
    out: list[str] = []
    if isinstance(node, str):
        if node.strip():
            out.append(node.rstrip())
    elif isinstance(node, (list, tuple)):
        for x in node:
            out += _flatten_str(x)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 3. 검색 — BM25(의존성 0) + 임베딩(선택) 하이브리드
# ═══════════════════════════════════════════════════════════════════════════

_WORD = re.compile(r"[가-힣]+|[A-Za-z]+|\d+")


def tokenize(s: str) -> list[str]:
    """
    한국어 법령용 간이 토크나이저.
    형태소 분석기(konlpy 등)를 안 쓴 이유: 설치가 무겁고 Python 3.14에서 불확실하다.
    대신 2~3글자 n-gram을 함께 넣어 '스프링클러설비' ↔ '스프링클러'를 잇는다.
    ⚠ 형태소 분석기보다 정확도가 낮다. 개선 여지로 남겨둔다.
    """
    s = unicodedata.normalize("NFKC", s)
    out: list[str] = []
    for w in _WORD.findall(s):
        out.append(w)
        if len(w) > 2:
            for n in (2, 3):
                out += [w[i:i + n] for i in range(len(w) - n + 1)]
    return out


class BM25:
    """Okapi BM25. 법령 질의는 전문용어가 그대로 겹쳐서 어휘 검색이 강하다."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.docs = k1, b, docs
        self.N = len(docs)
        self.dl = np.array([len(d) or 1 for d in docs], dtype="float32")
        self.avgdl = float(self.dl.mean()) if self.N else 1.0
        self.post: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(docs):
            for t, f in Counter(d).items():
                self.post.setdefault(t, []).append((i, f))
        self.idf = {
            t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.post.items()
        }

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(self.N, dtype="float32")
        for t in set(query):
            p = self.post.get(t)
            if not p:
                continue
            idf = self.idf[t]
            for i, f in p:
                s[i] += idf * (f * (self.k1 + 1)) / (
                    f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
        return s


def _norm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype="float32")
    if v.size == 0:
        return v
    lo, hi = float(v.min()), float(v.max())
    return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)


class LawIndex:
    def __init__(self, chunks: list[Chunk], embed_model: str | None = None):
        self.chunks = chunks
        for c in chunks:
            c.tokens = tokenize(f"{c.title} {c.text}")
        self.bm25 = BM25([c.tokens for c in chunks])
        self.emb = self.model = None
        if embed_model:
            if not HAS_ST:
                print("  ⚠ sentence-transformers 없음 → BM25 단독으로 진행")
            else:
                print(f"  · 임베딩 로드: {embed_model}")
                self.model = SentenceTransformer(embed_model)
                self.emb = self.model.encode(
                    [f"{c.title} {c.text}"[:512] for c in chunks],
                    normalize_embeddings=True, show_progress_bar=True)

    def search(self, query: str, k: int = 5, on_date: str | None = None,
               alpha: float = 0.5) -> list[tuple[float, Chunk]]:
        """
        on_date: 'YYYYMMDD' — 그 시점에 이미 시행 중이던 조문만 본다.
                 ⚠ 건축·소방 법령의 부칙상 기준시점은 보통 '허가 신청일(심의 포함)'이다.
                   사용승인일이나 준공일이 아니다.
        alpha:   임베딩이 있을 때 섞는 비율 (0=BM25만, 1=임베딩만)
        """
        s = self.bm25.scores(tokenize(query))
        if self.emb is not None and self.model is not None:
            q = self.model.encode([query], normalize_embeddings=True)[0]
            s = (1 - alpha) * _norm(s) + alpha * _norm(self.emb @ q)
        if on_date:
            s = s * np.array(
                [1.0 if (c.enforce_date and c.enforce_date <= on_date) else 0.0
                 for c in self.chunks], dtype="float32")

        seen: set = set()
        out: list[tuple[float, Chunk]] = []
        for i in np.argsort(-s):
            if s[i] <= 0:
                break
            c = self.chunks[i]
            key = (c.law_name, c.article_no, c.kind)
            if key in seen:                     # 같은 조문의 다른 판은 하나만
                continue
            seen.add(key)
            out.append((float(s[i]), c))
            if len(out) >= k:
                break
        return out


# ═══════════════════════════════════════════════════════════════════════════
# 4. 평가 — 정답을 아는 질의로만 잰다
# ═══════════════════════════════════════════════════════════════════════════
# 🔴 여기가 이 프로젝트의 진짜 자산이다. 대부분의 RAG에는 정답이 없어서
#    "붙였다"까지만 말할 수 있다. 여긴 Recall을 숫자로 낼 수 있다.
#    ⚠ 아래 5개는 착수용 최소 세트다. 30~50개로 늘려야 숫자가 의미를 갖는다.

# 정답은 '어느 조문/별표여야 하는가'로 지정한다.
# ⚠ 단어 포함 여부로 채점하면 안 된다 — 2026-12-24 실측에서 그렇게 했더니
#   '옥내소화전 설치 대상' 1위가 제8조(내진설계)인데도 100%가 나왔다. 가짜 점수였다.
EVAL: list[tuple[str, str]] = [
    # (질의, 정답으로 인정할 article_no — citation에 이 문자열이 있어야 한다)
    ("스프링클러설비를 설치하여야 하는 특정소방대상물", "[별표 4]"),
    ("창고시설 스프링클러설비 바닥면적 기준",          "[별표 4]"),
    ("옥내소화전설비를 설치하여야 하는 대상",          "[별표 4]"),
    ("자동화재탐지설비 설치 대상",                     "[별표 4]"),
    ("소방시설 설치를 면제받을 수 있는 기준",          "[별표 5]"),
    ("특정소방대상물의 범위와 분류",                   "[별표 2]"),
    ("건축물 외벽 마감재료의 방화 성능 기준",          "제61조"),
    ("강화된 소방시설기준을 소급 적용하는 대상",        "제13조"),
]


def evaluate(index: LawIndex, k: int = 5) -> float:
    print(f"\n{'─' * 74}\n평가 (Recall@{k}) — 정답 조문을 지정해서 잰다\n{'─' * 74}")
    hit = top1 = 0
    for q, gold in EVAL:
        res = index.search(q, k=k)
        ranks = [i for i, (_, c) in enumerate(res) if gold in c.article_no]
        ok = bool(ranks)
        hit += ok
        top1 += bool(ranks and ranks[0] == 0)
        mark = "✅" if ok else "❌"
        pos = f" (순위 {ranks[0] + 1})" if ranks else ""
        print(f"  {mark} {q}  → 정답 {gold}{pos}")
        for sc, c in res[:3]:
            star = " ←" if gold in c.article_no else ""
            print(f"        {sc:7.3f}  {c.citation}{star}")
        if not res:
            print("        (검색 결과 없음)")
    n = len(EVAL) or 1
    print(f"\n  ★ Recall@{k} = {hit}/{n} = {hit / n:.0%}"
          f"   ·   Top-1 정확도 = {top1}/{n} = {top1 / n:.0%}")
    return hit / n


# ═══════════════════════════════════════════════════════════════════════════
# 5. 실행
# ═══════════════════════════════════════════════════════════════════════════

TARGETS = [
    "소방시설 설치 및 관리에 관한 법률 시행령",
    "건축법 시행령",
]


def build(law_names: list[str], editions_per_law: int = 2,
          embed_model: str | None = None) -> LawIndex:
    chunks: list[Chunk] = []
    for name in law_names:
        print(f"\n▶ {name}")
        eds, err = list_editions(name)
        if not eds:
            print(f"  ✗ 연혁 조회 실패 — 건너뛴다 (추정하지 않는다): {err}")
            continue
        print(f"  · 연혁 {len(eds)}판 확인 → 최신 {editions_per_law}판 색인")
        for ed in eds[:editions_per_law]:
            law, err = fetch_edition(ed["MST"])
            if law is None:
                print(f"  ✗ MST={ed['MST']} 전문 조회 실패: {err}")
                continue
            cs = chunk_edition(law, ed)
            chunks += cs
            tag = f" [{ed['현행연혁코드']}]" if ed["현행연혁코드"] else ""
            print(f"  · 시행 {ed['시행일자']}{tag} → 조각 {len(cs)}개")
            time.sleep(REQUEST_INTERVAL_SEC)      # 공공 API 예의
    print(f"\n총 {len(chunks)}개 조각 색인")
    if not chunks:
        raise SystemExit(
            "색인할 조각이 없다.\n"
            f"  · 현재 OC: {LAW_API_OC}\n"
            "  · OC 인증 오류라면 open.law.go.kr에서 **서버 IP 등록**을 확인할 것.\n"
            "    (법제처는 OC마다 호출 IP를 등록받는다. 네트워크가 바뀌면 다시 막힌다)")
    return LawIndex(chunks, embed_model=embed_model)


def main() -> None:
    require_oc()
    ap = argparse.ArgumentParser(description="법령 조문 검색 RAG 프로토타입")
    ap.add_argument("--editions", type=int, default=2, help="법령당 색인할 판 수")
    ap.add_argument("--embed", default=None, help="sentence-transformers 모델명")
    ap.add_argument("-q", "--query", default=None, help="단발 질의")
    a = ap.parse_args()

    print(f"OC={LAW_API_OC} · 임베딩 사용 가능={HAS_ST}"
          f"{'' if HAS_ST else '  → BM25 단독 (정상 동작)'}")
    index = build(TARGETS, editions_per_law=a.editions, embed_model=a.embed)

    if a.query:
        for sc, c in index.search(a.query, k=5):
            print(f"\n{sc:7.3f}  {c.citation}\n{c.text[:300]}")
        return

    evaluate(index, k=5)

    print(f"\n{'─' * 74}\n날짜 필터 — 허가 신청일 기준 (절대 원칙 3번)\n{'─' * 74}")
    for d in ("20130101", "20260101"):
        res = index.search("창고시설 스프링클러설비 바닥면적 기준", k=2, on_date=d)
        print(f"  [{d} 시점]")
        for sc, c in res:
            print(f"      {sc:7.3f}  {c.citation}")
        if not res:
            print("      (해당 시점 유효 조문 없음 — 색인한 판이 모두 그 이후일 수 있다)")

    print("""
──────────────────────────────────────────────────────────────────────────
다음 단계
──────────────────────────────────────────────────────────────────────────
  1. EVAL을 30~50개로 늘린다 → Recall 숫자가 의미를 갖는다
     (지금은 8개뿐이라 Top-1 12%가 1건 차이로 흔들린다)
  2. 생성 단계(AG)를 붙인다 — 지금은 검색(R)만 있다
     찾은 조문만 LLM에 주고 "이것만 보고 답해, 없으면 없다고 해"
  3. 형태소 분석기 (지금은 2~3자 n-gram 간이 토크나이저)
  4. 임베딩 하이브리드:  pip install sentence-transformers
       python3 law_rag.py --embed <한국어 임베딩 모델>
     ⚠ Python 3.14에서 torch 휠이 없으면 설치가 실패한다.
       그래도 이 파일은 BM25로 계속 동작한다 — 그게 이 설계의 이유다
  5. 별표 분할을 더 정교하게 (지금은 700자 넘으면 항목 경계에서 끊는 방식)
  6. 판정에는 끝까지 쓰지 않는다. 근거 조문 포인터까지만
""")


if __name__ == "__main__":
    main()
