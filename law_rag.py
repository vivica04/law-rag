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
  (여기까지 EVAL 8개. 2026-12-30에 40개로 확대, 검색 로직은 그대로)
  EVAL 40개              → Recall@5 95%  /  Top-1 48%
    ⚠ 성능 향상이 아니다. 최초 8개는 여전히 75% / 12%, 추가 32개가 100% / 56%다.
  + 목 단위 분리·머리줄 가중·n-gram 정규화
                         → Recall@5 95%  /  Top-1 62%   (조각 806개, 같은 40개)
  held-out 40개(heldout.py) → Top-1 65% → 78%, Recall@5는 95% 그대로
  EVAL 104개 (2026-12-31, 어려운 질의 64개 추가. 검색 로직은 그대로)
                         → Recall@5 87%  /  Top-1 56%
    ⚠ 성능 하락이 아니다. 기존 40개는 여전히 95% / 62%, 추가 64개가 81% / 52%다.

  ⚠ 처음에는 Recall 100%가 나왔으나 가짜였다. 평가를 '질의어가 본문에
    포함되면 통과'로 짰기 때문이다 ("옥내소화전 설치 대상"의 1위가
    제8조 내진설계인데도 통과했다). 정답 조문을 지정하는 방식으로 교체했다.

【 의존성 】
  requests + numpy + 표준 라이브러리. 임베딩(선택)은 --embed로만,
  anthropic(선택)은 --answer로만 쓴다.

실행:
  cp .env.example .env   # LAW_API_OC 채우기 (law.go.kr Open API 신청 ID)
  pip install -r requirements.txt
  python3 law_rag.py
  python3 law_rag.py -q "창고 스프링클러 설치 기준"
  python3 law_rag.py --editions 3
  python3 law_rag.py -q "소화기 내용연수" --answer   # 찾은 조문만 근거로 답변
  python3 law_rag.py --heldout       # 튜닝에 쓰지 않는 세트로 측정 (합계만)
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
    heading: str = ""          # 별표의 목 머리줄 ('다. 옥내소화전설비를 설치해야 하는 …')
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
        for pi, (head, part) in enumerate(_split_items(lines), start=1):
            chunks.append(Chunk(
                doc_id=f"{meta['MST']}:별표{no}{branch}#{pi}", kind="별표",
                article_no=label, title=f"{title} ({pi}부)" if pi > 1 else title,
                enforce_date=ed_date, text=part, heading=head, **base,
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


# 별표의 '호'(1.)와 '목'(가.) 시작 줄. 줄바꿈으로 잘린 '…한 / 다.'는 뒤에 글이 없어 걸리지 않는다
_HO = re.compile(r"^\s*\d+\.\s")
_MOK = re.compile(r"^\s*[가-힣]\.\s+\S")


def _split_items(lines: list[str], min_len: int = 200) -> list[tuple[str, str]]:
    """
    긴 목(min_len자 이상)은 앞뒤 목과 섞지 않고 따로 떼고, 머리줄을 함께 돌려준다.
    별표4는 목 하나가 설비 하나라서, 섞이면 '무엇의 설치 대상인지'가 사라진다.
    짧은 목(별표1의 설비 목록 등)은 합친다 — 낱개로 두면 짧은 조각이 1위를 독차지한다.
    """
    blocks: list[list[str]] = []
    for ln in lines:
        if not blocks or _MOK.match(ln) or _HO.match(ln):
            blocks.append([])
        blocks[-1].append(ln)

    out: list[tuple[str, str]] = []
    acc: list[str] = []
    for b in blocks:
        if _MOK.match(b[0]) and sum(len(x) + 1 for x in b) >= min_len:
            out += [("", p) for p in _split_table(acc)]
            acc = []
            out += [(b[0].strip(), p) for p in _split_table(b)]
        else:
            acc += b
    return out + [("", p) for p in _split_table(acc)]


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
    2~3글자 n-gram을 함께 넣어 '스프링클러설비' ↔ '스프링클러', '소화기구' ↔ '소화기'를 잇는다.
    형태소 분석기 Kiwi도 재 봤지만(2026-12-31) 일상어 질의에서 더 많이 놓쳐 쓰지 않는다. README 참조.
    """
    s = unicodedata.normalize("NFKC", s)
    out: list[str] = []
    for w in _WORD.findall(s):
        out.append(w)
        if len(w) > 2:
            for n in (2, 3):
                out += [w[i:i + n] for i in range(len(w) - n + 1)]
    return out


def query_weights(query: str) -> dict[str, float]:
    """
    질의 토큰별 가중치. 단어 하나가 토큰 n개로 쪼개지면 각각 1/√n로 낮춘다.
    안 그러면 '옥내소화전설비'(토큰 12개)가 '설치'·'대상'(1개씩)을 압도해, 설비 이름을
    여러 번 언급만 하는 조각이 설치 대상을 정의하는 조각을 이긴다.
    """
    w: dict[str, float] = {}
    for word in _WORD.findall(unicodedata.normalize("NFKC", query)):
        toks = set(tokenize(word))
        for t in toks:
            w[t] = max(w.get(t, 0.0), len(toks) ** -0.5)
    return w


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

    def scores(self, query: dict[str, float]) -> np.ndarray:
        s = np.zeros(self.N, dtype="float32")
        for t, w in query.items():
            p = self.post.get(t)
            if not p:
                continue
            idf = w * self.idf[t]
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


# 제목·머리줄은 '이 조각이 무엇에 관한 것인지'라 본문보다 무겁게 센다.
# 2~5배에서 결과가 비슷해 중간값을 쓴다 (2026-12-30).
TITLE_WEIGHT = 3


class LawIndex:
    def __init__(self, chunks: list[Chunk], embed_model: str | None = None):
        self.chunks = chunks
        for c in chunks:
            c.tokens = (tokenize(f"{c.title} {c.heading}") * TITLE_WEIGHT
                        + tokenize(c.text))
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
        on_date: 'YYYYMMDD' — 그 시점에 시행 중이던 조문만 본다. 아직 시행 전인 판과
                 그 전에 개정되어 밀려난 옛 판은 모두 뺀다.
                 ⚠ 건축·소방 법령의 부칙상 기준시점은 보통 '허가 신청일(심의 포함)'이다.
                   사용승인일이나 준공일이 아니다.
        alpha:   임베딩이 있을 때 섞는 비율 (0=BM25만, 1=임베딩만)
        """
        s = self.bm25.scores(query_weights(query))
        if self.emb is not None and self.model is not None:
            q = self.model.encode([query], normalize_embeddings=True)[0]
            s = (1 - alpha) * _norm(s) + alpha * _norm(self.emb @ q)
        if on_date:
            def key(c): return (c.law_name, c.kind, c.article_no or c.title)
            latest: dict[tuple, str] = {}
            for c in self.chunks:
                if c.enforce_date and c.enforce_date <= on_date:
                    latest[key(c)] = max(latest.get(key(c), ""), c.enforce_date)
            s = s * np.array([1.0 if latest.get(key(c)) == c.enforce_date else 0.0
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
#    ⚠ 표본 104개면 1건이 약 1%p다. 몇 %p 차이를 개선으로 읽지 말 것.

# 정답은 '어느 법령의 어느 조문/별표여야 하는가'로 지정한다.
# ⚠ 단어 포함 여부로 채점하면 안 된다 — 2026-12-24 실측에서 그렇게 했더니
#   '옥내소화전 설치 대상' 1위가 제8조(내진설계)인데도 100%가 나왔다. 가짜 점수였다.
# ⚠ 법령명과 article_no가 모두 '정확히' 같아야 정답이다. 두 법령에 같은 번호가 있고
#   (제8조, 제34조, [별표 1] …), 부분 일치로 보면 제61조가 제61조의2에도 걸린다.
# ⚠ 질의는 검색 결과를 보기 전에 확정했고, 틀렸다고 빼거나 고치지 않는다.
#   정답은 '별표 N과 같다'고 위임만 하는 조문이 아니라 내용이 실제로 있는 곳이다.
_FIRE = "소방시설 설치 및 관리에 관한 법률 시행령"
_BLDG = "건축법 시행령"

EVAL: list[tuple[str, str, str]] = [
    # (질의, 법령명, 정답 article_no)
    # ── 최초 8개 (2026-12-24)
    ("스프링클러설비를 설치하여야 하는 특정소방대상물", _FIRE, "[별표 4]"),
    ("창고시설 스프링클러설비 바닥면적 기준", _FIRE, "[별표 4]"),
    ("옥내소화전설비를 설치하여야 하는 대상", _FIRE, "[별표 4]"),
    ("자동화재탐지설비 설치 대상", _FIRE, "[별표 4]"),
    ("소방시설 설치를 면제받을 수 있는 기준", _FIRE, "[별표 5]"),
    ("특정소방대상물의 범위와 분류", _FIRE, "[별표 2]"),
    ("건축물 외벽 마감재료의 방화 성능 기준", _BLDG, "제61조"),
    ("강화된 소방시설기준을 소급 적용하는 대상", _FIRE, "제13조"),
    # ── 추가 32개 (2026-12-30, 색인한 두 판의 원문에서 근거 문구 확인)
    ("단독경보형 감지기를 달아야 하는 건물", _FIRE, "[별표 4]"),
    ("비상방송설비는 연면적 몇 제곱미터부터 설치하나", _FIRE, "[별표 4]"),
    ("터널에 설치해야 하는 소방시설", _FIRE, "[별표 4]"),
    ("오피스텔은 어떤 특정소방대상물로 분류되나", _FIRE, "[별표 2]"),
    ("강의실의 수용인원은 어떻게 계산하나", _FIRE, "[별표 7]"),
    ("공사 현장에 두어야 하는 임시소방시설 종류", _FIRE, "[별표 8]"),
    ("소방시설관리업 등록에 필요한 기술인력", _FIRE, "[별표 9]"),
    ("소방시설법 위반행위별 과태료 금액", _FIRE, "[별표 10]"),
    ("건축허가 때 소방서장 동의를 받아야 하는 건물 규모", _FIRE, "제7조"),
    ("지진에 견디도록 설계해야 하는 소방시설", _FIRE, "제8조"),
    ("성능위주설계를 해야 하는 아파트 층수", _FIRE, "제9조"),
    ("단독주택에 갖춰야 하는 소화기와 감지기", _FIRE, "제10조"),
    ("소화기 내용연수는 몇 년인가", _FIRE, "제19조"),
    ("방염 처리 대상 물품에 커튼이나 카펫이 포함되나", _FIRE, "제31조"),
    ("자체점검에서 나온 소화펌프 고장 같은 중대위반사항", _FIRE, "제34조"),
    ("소방시설관리사 시험 합격 기준 점수", _FIRE, "제44조"),
    ("대수선에 해당하는 공사 범위", _BLDG, "제3조의2"),
    ("건축신고만으로 지을 수 있는 소규모 건축물", _BLDG, "제11조"),
    ("가설건축물 축조 신고 대상", _BLDG, "제15조"),
    ("조경을 하지 않아도 되는 건축물", _BLDG, "제27조"),
    ("공개공지를 확보해야 하는 건축물", _BLDG, "제27조의2"),
    ("거실에서 직통계단까지 보행거리 제한", _BLDG, "제34조"),
    ("옥상 난간 높이 기준", _BLDG, "제40조"),
    ("방화구획을 해야 하는 건축물 연면적", _BLDG, "제46조"),
    ("주요구조부를 내화구조로 해야 하는 건축물", _BLDG, "제56조"),
    ("60분 방화문과 30분 방화문의 차이", _BLDG, "제64조"),
    ("대지를 분할할 수 있는 최소 면적", _BLDG, "제80조"),
    ("일조권 때문에 건물 높이를 제한하는 기준", _BLDG, "제86조"),
    ("비상용 승강기를 설치해야 하는 건물 높이", _BLDG, "제90조"),
    ("건축면적과 바닥면적 산정 방법", _BLDG, "제119조"),
    ("제2종 근린생활시설에 해당하는 용도", _BLDG, "[별표 1]"),
    ("조경 의무를 위반한 건축물의 이행강제금 금액", _BLDG, "[별표 15]"),
    # ── 어려운 64개 (2026-12-31, 검색 코드·결과를 보지 않은 LLM이 원문만 보고 작성, 측정 전 동결)
    #    별표4 설비 22개 — 이름을 넣은 질의
    ("10평짜리 작은 가게에도 소화기 둬야 하나요", _FIRE, "[별표 4]"),
    ("오피스텔 주방 자동소화장치는 몇 층부터 달아야 하나요", _FIRE, "[별표 4]"),
    ("4층 사무실 바닥면적이 300㎡인데 옥내소화전 있어야 하나", _FIRE, "[별표 4]"),
    ("6층 건물이면 스프링클러 전 층에 다 달아야 하나요", _FIRE, "[별표 4]"),
    ("입원실 있는 동네 의원 간이스프링클러 의무인가요", _FIRE, "[별표 4]"),
    ("기계식 주차장 20대 이상이면 물분무 소화설비 넣어야 하나", _FIRE, "[별표 4]"),
    ("공장 1, 2층 합쳐서 9천㎡ 넘으면 옥외소화전 필요한가요", _FIRE, "[별표 4]"),
    ("빌라 단독경보형 감지기 서로 연동되는 걸로 달아야 하나요", _FIRE, "[별표 4]"),
    ("직원 50명 넘게 일하는 실내 작업장 비상경보설비 의무야?", _FIRE, "[별표 4]"),
    ("전통시장은 면적 상관없이 자동화재탐지설비 해야 하나요", _FIRE, "[별표 4]"),
    ("도서관에도 시각경보기 달아야 하나요", _FIRE, "[별표 4]"),
    ("지하 3층까지 있는 건물인데 비상방송설비 해야 돼?", _FIRE, "[별표 4]"),
    ("방재실에 24시간 근무자 있으면 자동화재속보설비 빼도 되나요", _FIRE, "[별표 4]"),
    ("계약전류 100암페어 넘는 건물 누전경보기 기준", _FIRE, "[별표 4]"),
    ("5층짜리 병원에 인명구조기구 뭐 갖춰놔야 하나요", _FIRE, "[별표 4]"),
    ("교회 예배당에 객석유도등 설치해야 하나요", _FIRE, "[별표 4]"),
    ("지하층 450㎡ 넘으면 비상조명등은 그 층에만 달면 되나", _FIRE, "[별표 4]"),
    ("지하에 있는 1천㎡ 매장 제연설비 대상인가요", _FIRE, "[별표 4]"),
    ("지하 포함해서 7층이면 연결송수관 전 층에 필요한가요", _FIRE, "[별표 4]"),
    ("상가 지하실 150㎡인데 연결살수설비 해야 하나요", _FIRE, "[별표 4]"),
    ("비상콘센트는 11층부터만 설치하면 되나요", _FIRE, "[별표 4]"),
    ("30층 넘는 건물 무선통신보조설비 몇 층부터 해야 하나요", _FIRE, "[별표 4]"),
    #    별표4 설비 22개 — 이름을 쓰지 않은 일상어
    ("빨간 통 들고 가루 뿌려서 불 끄는 거 몇 평부터 둬야 해", _FIRE, "[별표 4]"),
    ("가스레인지 위 후드에서 불나면 저절로 꺼주는 거 아파트 필수인가", _FIRE, "[별표 4]"),
    ("복도 벽 빨간 함에 호스 들어있는 거 어떤 건물에 있어야 하나요", _FIRE, "[별표 4]"),
    ("뜨거워지면 머리 위에서 알아서 물 뿌려주는 거 큰 창고에 필수인가", _FIRE, "[별표 4]"),
    ("작은 산후조리원에 약식으로 다는 천장 자동 물뿌리개 기준", _FIRE, "[별표 4]"),
    ("서버실에 물 대신 가스 뿜어서 불 끄는 시설 몇 평부터 필요해", _FIRE, "[별표 4]"),
    ("건물 바깥 마당에 세워두는 소방호스 꽂는 빨간 기둥 언제 설치해", _FIRE, "[별표 4]"),
    ("천장에 하나씩 붙이는 건전지식 연기 알람 작은 유치원도 달아야 하나", _FIRE, "[별표 4]"),
    ("불난 걸 본 사람이 눌러서 울리는 비상벨 130평 건물에 있어야 하나", _FIRE, "[별표 4]"),
    ("연기나 열을 알아채서 건물 전체에 벨 울려주는 거 목욕탕은 몇 평부터", _FIRE, "[별표 4]"),
    ("귀 안 들리는 사람도 알게 번쩍이는 빛으로 불났다고 알려주는 장치", _FIRE, "[별표 4]"),
    ("불나면 스피커로 대피하라고 안내 나오는 시설 11층 건물에 필요한가", _FIRE, "[별표 4]"),
    ("불나면 119에 알아서 신고해주는 기계 요양병원에 있어야 하나요", _FIRE, "[별표 4]"),
    ("전기가 새면 삐 하고 알려주는 장치는 어떤 건물에 달아야 해", _FIRE, "[별표 4]"),
    ("연기 속에서 숨 쉬게 등에 메는 공기통 극장에도 비치해야 하나요", _FIRE, "[별표 4]"),
    ("문 위에 초록색 사람 뛰어가는 그림 불빛 안 달아도 되는 곳은?", _FIRE, "[별표 4]"),
    ("정전돼도 대피할 수 있게 저절로 켜지는 복도 전등 몇 층 건물부터", _FIRE, "[별표 4]"),
    ("불났을 때 연기를 밖으로 빼주는 시설 영화관에 꼭 있어야 하나요", _FIRE, "[별표 4]"),
    ("소방차가 물 밀어 넣어 위층에서 소방관이 호스 꽂아 쓰는 배관 기준", _FIRE, "[별표 4]"),
    ("소방차가 밖에서 물 대주면 지하 천장에서 뿌려지는 거 학교도 필요해?", _FIRE, "[별표 4]"),
    ("불 끄러 온 소방관이 장비 전원 꽂는 데가 고층건물 몇 층부터 있어야 해", _FIRE, "[별표 4]"),
    ("지하 깊은 데서도 소방관 무전기 잘 터지게 해주는 장치 언제 필요해", _FIRE, "[별표 4]"),
    #    다른 조문 20개(시드 20261231 무작위) — 일상어
    ("창문이 있는데도 창 없는 층으로 치는 기준이 뭐야", _FIRE, "제2조"),
    ("소방 규정이 아직도 맞는지 정부가 몇 년마다 다시 따져보나요", _FIRE, "제51조"),
    ("소방서에서 고치라고 했는데 건물주가 아프면 미룰 수 있나요", _FIRE, "제49조"),
    ("장애인이 쓰는 소방시설은 장애인한테 맞게 따로 달아야 하나요", _FIRE, "제11조"),
    ("소방시설관리사 1차 붙고 2차 떨어지면 1차 또 봐야 하나요", _FIRE, "제38조"),
    ("소방서가 일 처리하면서 내 주민번호 봐도 되는 거야?", _FIRE, "제50조"),
    ("소방서가 건물 소방설비 상태를 실시간으로 들여다보는 전산망 대상 건물", _FIRE, "제12조"),
    ("헬스장 커튼이랑 벽지 불에 잘 안 타는 걸로 해야 하나요", _FIRE, "제30조"),
    ("소방 관련 심의하는 위원이 상대편 친척이면 빼달라고 할 수 있나", _FIRE, "제24조"),
    ("소방설비기사 있으면 소방시설관리사 시험 바로 볼 수 있나요", _FIRE, "제37조"),
    ("작은 건물 짓는 허가를 구청장 대신 동장이나 면장이 내줄 수 있나", _BLDG, "제117조"),
    ("불법으로 늘려 지은 집을 모르고 샀는데 벌금 깎아주나요", _BLDG, "제115조의4"),
    ("건축 규제 풀어주는 특별한 구역에 LH나 코레일 건물도 들어가나", _BLDG, "제106조"),
    ("집 허물고 같은 크기로 다시 짓는 거랑 새로 짓는 거랑 뭐가 달라", _BLDG, "제2조"),
    ("고시원 방과 방 사이 벽도 정해진 기준대로 지어야 하나요", _BLDG, "제53조"),
    ("옆 건물이랑 틈 없이 딱 붙여 지어도 되는 동네는 어디예요", _BLDG, "제81조"),
    ("옛날 서류에만 있는 오래된 건물을 지금 건물 장부에 옮겨 적으려면", _BLDG, "제25조"),
    ("100평짜리 피시방인데 밖으로 바로 나가는 문이 있어야 하나요", _BLDG, "제39조"),
    ("건물이 몇 층 넘으면 구청 말고 서울시장 허락을 받아야 하나요", _BLDG, "제8조"),
    ("이웃끼리 담장이랑 지붕 모양 맞춰 짓기로 약속할 때 누가 낄 수 있어", _BLDG, "제110조의3"),
]


def evaluate(index: LawIndex, k: int = 5, dataset: list[tuple[str, str, str]] = EVAL,
             detail: bool = True) -> float:
    """detail=False면 합계만 찍는다 — held-out은 질의별 성패를 보면 train set이 된다."""
    print(f"\n{'─' * 74}\n평가 (Recall@{k}) — 정답 조문을 지정해서 잰다\n{'─' * 74}")
    hit = top1 = 0
    for q, law, gold in dataset:
        res = index.search(q, k=k)
        ranks = [i for i, (_, c) in enumerate(res)
                 if c.law_name == law and c.article_no == gold]
        ok = bool(ranks)
        hit += ok
        top1 += bool(ranks and ranks[0] == 0)
        if not detail:
            continue
        mark = "✅" if ok else "❌"
        pos = f" (순위 {ranks[0] + 1})" if ranks else ""
        print(f"  {mark} {q}  → 정답 {law} {gold}{pos}")
        for i, (sc, c) in enumerate(res[:3]):
            star = " ←" if i in ranks else ""
            print(f"        {sc:7.3f}  {c.citation}{star}")
        if not res:
            print("        (검색 결과 없음)")
    n = len(dataset) or 1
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


def covered_from(chunks: list[Chunk]) -> str:
    """
    색인한 판으로 온전히 답할 수 있는 첫날. 그 전 날짜는 일부 조문만 남아
    있는 조문도 '없다'고 답하게 된다. 판은 그 안의 마지막 조문이 시행된 날부터 온전하다.
    """
    full: dict[tuple[str, str], str] = {}
    for c in chunks:
        k = (c.law_name, c.doc_id.split(":")[0])
        full[k] = max(full.get(k, ""), c.enforce_date)
    first: dict[str, str] = {}
    for (law, _), d in full.items():
        first[law] = min(first.get(law, d), d)
    return max(first.values())


def build(law_names: list[str], editions_per_law: int = 2,
          embed_model: str | None = None) -> LawIndex:
    chunks: list[Chunk] = []
    failures: list[str] = []
    for name in law_names:
        print(f"\n▶ {name}")
        eds, err = list_editions(name)
        if not eds:
            print(f"  ✗ 연혁 조회 실패 — 건너뛴다 (추정하지 않는다): {err}")
            failures.append(name)
            continue
        print(f"  · 연혁 {len(eds)}판 확인 → 최신 {editions_per_law}판 색인")
        for ed in eds[:editions_per_law]:
            law, err = fetch_edition(ed["MST"])
            if law is None:
                print(f"  ✗ MST={ed['MST']} 전문 조회 실패: {err}")
                failures.append(f"{name}(시행 {ed['시행일자']})")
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
    index = LawIndex(chunks, embed_model=embed_model)
    index.failures = failures
    return index


def main() -> None:
    require_oc()
    ap = argparse.ArgumentParser(description="법령 조문 검색 RAG 프로토타입")
    ap.add_argument("--editions", type=int, default=2, help="법령당 색인할 판 수")
    ap.add_argument("--embed", default=None, help="sentence-transformers 모델명")
    ap.add_argument("-q", "--query", default=None, help="단발 질의")
    ap.add_argument("--heldout", action="store_true",
                    help="튜닝에 쓰지 않는 heldout.py로 잰다 (합계만 출력)")
    ap.add_argument("--answer", action="store_true",
                    help="-q의 질의에 찾은 조문만 근거로 답한다 (Claude API 필요, 유료)")
    ap.add_argument("--date", default=None, metavar="YYYYMMDD",
                    help="이 날 시행 중인 조문만 본다 (--answer의 기본값은 오늘)")
    a = ap.parse_args()
    if a.answer and not a.query:
        ap.error("--answer는 -q와 함께 쓴다")
    if a.date:
        try:
            time.strptime(a.date, "%Y%m%d")
        except ValueError:
            ap.error("--date는 YYYYMMDD 형식의 날짜여야 한다")

    print(f"OC={LAW_API_OC} · 임베딩 사용 가능={HAS_ST}"
          f"{'' if HAS_ST else '  → BM25 단독 (정상 동작)'}")
    index = build(TARGETS, editions_per_law=a.editions, embed_model=a.embed)

    if a.answer:
        from generate import GenerationError, answer, render
        day = a.date or time.strftime("%Y%m%d")
        if index.failures:
            sys.exit(f"\n🔴 불러오지 못한 법령이 있어 답하지 않습니다: {', '.join(index.failures)}")
        if day < (first := covered_from(index.chunks)):
            sys.exit(f"\n🔴 색인한 판으로는 {first}부터 답할 수 있습니다. "
                     "더 앞선 날짜는 --editions로 판 수를 늘리세요.")
        try:
            print("\n" + render(answer(index, a.query, on_date=day), day))
        except GenerationError as e:
            sys.exit(f"\n🔴 답변을 만들지 못했습니다: {e}")
        return

    if a.query:
        for sc, c in index.search(a.query, k=5, on_date=a.date):
            print(f"\n{sc:7.3f}  {c.citation}\n{c.text[:300]}")
        return

    if a.heldout:
        from heldout import HELDOUT
        evaluate(index, k=5, dataset=HELDOUT, detail=False)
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
  1. 일상어 질의에서 별표4의 맞는 설비를 찾는다 — EVAL의 어려운 질의가 이걸 잰다
  2. 생성 단계(generate.py, --answer)의 답변 품질을 잰다 — 아직 평가 세트가 없다
  3. 임베딩 하이브리드:  pip install sentence-transformers
       python3 law_rag.py --embed <한국어 임베딩 모델>
     ⚠ Python 3.14에서 torch 휠이 없으면 설치가 실패한다.
       그래도 이 파일은 BM25로 계속 동작한다 — 그게 이 설계의 이유다
  4. 별표 분할을 더 정교하게 (지금은 700자 넘으면 항목 경계에서 끊는 방식)
  5. 판정에는 끝까지 쓰지 않는다. 근거 조문 포인터까지만
""")


if __name__ == "__main__":
    main()
