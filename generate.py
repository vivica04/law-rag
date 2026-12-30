# -*- coding: utf-8 -*-
"""
generate.py — 찾은 조문만 근거로 답한다 (RAG의 생성 단계)

지키는 방법 (프롬프트만 믿지 않는다)
  · 검색 결과가 없으면 Claude를 부르지 않고 "없다"고 답한다
  · 조문은 search_result 블록으로 주고, 인용 위치는 API가 돌려준 색인으로 읽는다.
    화면에 찍는 인용문은 모델이 쓴 글이 아니라 우리가 보낸 원문이다
  · API는 모든 문장에 인용이 붙는다고 보장하지 않는다. 그래서 줄 단위로 검사해
    인용이 없는 줄, 인용한 원문에 없는 숫자가 든 줄은 버리고 몇 줄 버렸는지 밝힌다
  · 남은 줄이 없으면 "없다"고 답한다

⚠ 막지 못하는 것: 인용은 붙었지만 원문을 잘못 풀어 쓴 문장. 인용문을 함께 찍는 이유다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MODEL = "claude-opus-5-6"
MAX_TOKENS = 16000

NO_ANSWER = "찾은 조문에는 답이 없습니다."
PARTIAL = "질문의 나머지 부분은 찾은 조문에 없습니다."

SYSTEM = f"""당신은 한국 법령 조문 검색 도구의 답변 작성기다. 사용자 메시지의 검색 결과(조문·별표 원문)만이 유일한 근거다.

- 검색 결과에 적힌 내용만 쓴다. 알고 있는 법령 지식, 다른 조문, 일반 상식으로 보충하지 않는다. 틀렸거나 오래돼 보여도 검색 결과를 따른다.
- 한 줄에 한 문장씩 쓰고, 모든 문장에 근거를 인용한다. 인용할 원문이 없는 문장(인사, 머리말, 요약, 조언)은 쓰지 않는다.
- 숫자와 단위는 원문 표기 그대로 쓴다(3천㎡를 3,000㎡로 바꾸지 않는다).
- 예외와 단서("다만", "제외한다")가 답을 바꾸면 반드시 함께 쓴다.
- 해석하거나 판정하지 않는다. 특정 건물이 해당하는지 묻더라도 결론을 내리지 말고 조문이 정한 기준만 옮긴다.
- 다른 조문이나 별표를 보라고만 적혀 있고 그 내용이 검색 결과에 없으면, 내용을 추측하지 않는다.
- 검색 결과로 답할 수 없으면 다른 말 없이 정확히 이 한 줄만 쓴다: {NO_ANSWER}
- 일부만 답할 수 있으면 답할 수 있는 만큼 쓰고, 마지막 줄에 정확히 이렇게 쓴다: {PARTIAL}
- 마크다운 서식과 표를 쓰지 않는다."""


class GenerationError(RuntimeError):
    """답을 만들지 못했다. '조문에 답이 없다'와는 다르므로 구분해서 알린다."""


@dataclass
class Source:
    chunk: object               # law_rag.Chunk
    blocks: list[str]           # 우리가 보낸 원문. 인용문은 여기서만 꺼낸다

    @property
    def citation(self) -> str:
        # '(5부)'는 색인용 조각 번호다. 법령에는 없으므로 출처에 찍지 않는다
        return re.sub(r" \(\d+부\)(?=\) \[시행)", "", self.chunk.citation)


@dataclass
class Line:
    text: str
    refs: list[tuple[int, int, int]] = field(default_factory=list)  # (출처, 시작, 끝)


@dataclass
class Answer:
    lines: list[Line]           # 비어 있으면 '없다'
    sources: list[Source]
    dropped: int = 0            # 근거 검사에서 버린 줄 수
    partial: bool = False


# ── 원문 → 인용 단위 ─────────────────────────────────────────────────────
_UNIT = re.compile(r"^\s*(?:[①-⑳]|\d+\s*[.)]|[가-힣]\s*[.)])\s*\S")
_ROW = re.compile(r"^\s*[├┠┣┌┏└┗]")
_IN_ROW = re.compile(r"^\s*[│┃]")
_BOX = re.compile(r"[─-╿]+")


def _clean(s: str) -> str:
    return " ".join(_BOX.sub(" ", s).split())


def split_units(text: str) -> list[str]:
    """항·호·목 또는 표의 행 단위로 나눈다. 이 단위가 인용의 최소 크기다."""
    out: list[list[str]] = [[]]
    for ln in text.split("\n"):
        if _ROW.match(ln) or _UNIT.match(ln):
            out.append([])
        out[-1].append(ln)
    units = ["\n".join(u) for u in out]
    return [u for u in units if _clean(u)]


def gather_source(index, chunk) -> Source:
    """별표의 목이 여러 조각으로 잘렸으면 같은 목을 모두 모은다 — 일부만 주면 기준이 빠진다."""
    if chunk.kind != "별표":
        return Source(chunk, split_units(chunk.text))
    base = chunk.doc_id.split("#")[0]
    parts = [c for c in index.chunks if c.doc_id.split("#")[0] == base]
    if chunk.heading:
        text = "\n".join(c.text for c in parts if c.heading == chunk.heading)
        return Source(chunk, split_units(text))
    at = parts.index(chunk)
    before = [ln for c in parts[:at] for ln in c.text.split("\n")]
    after = [ln for c in parts[at + 1:] for ln in c.text.split("\n")]
    lines = chunk.text.split("\n")
    head = _open_table_header(before)
    # 조각이 표의 행 중간에서 잘렸으면 그 행을 끝까지 잇는다. 잇지 않으면 "연결살수설비 및 연"
    # 에서 끊겨 설비 하나가 빠진다 (별표6, 2026-12-31 실제로 겪었다)
    if head and _IN_ROW.match(lines[0]):
        cut = next(i for i in range(len(before) - 1, -1, -1) if not _IN_ROW.match(before[i]))
        lines = before[cut + 1:] + lines
    if _IN_ROW.match(lines[-1]):
        for ln in after:
            if not _IN_ROW.match(ln):
                break
            lines.append(ln)
    return Source(chunk, ([head] if head else []) + split_units("\n".join(lines)))


def _open_table_header(before: list[str]) -> str:
    """
    조각이 표 중간에서 시작하면 그 표의 머리글을 돌려준다.
    머리글이 없으면 과태료 '300'이 만원인지 알 수 없다 (2026-12-30 실제로 겪었다).
    """
    start = None
    for i, ln in enumerate(before):
        if ln.strip()[:1] in ("┌", "┏"):
            start = i
        elif ln.strip()[:1] in ("└", "┗"):
            start = None
    if start is None:
        return ""
    end = next((i for i in range(start + 1, len(before))
                if before[i].strip()[:1] in ("├", "┠", "┣")), len(before))
    if start and "단위" in before[start - 1]:
        start -= 1
    return "\n".join(before[start:end])


def _request(query: str, sources: list[Source]) -> dict:
    content: list[dict] = [{
        "type": "search_result",
        "source": s.chunk.doc_id,
        "title": s.citation,
        "content": [{"type": "text", "text": b} for b in s.blocks],
        "citations": {"enabled": True},
    } for s in sources]
    content.append({"type": "text", "text": f"질문: {query}"})
    return dict(
        model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM,
        output_config={"effort": "medium"},
        # 안전 분류기가 잘못 거절하면 API가 다른 모델로 한 번 더 시도한다
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        messages=[{"role": "user", "content": content}],
    )


# ── 응답 검사 ────────────────────────────────────────────────────────────
_FOLLOWS = re.compile(r"(?:다만|단,|이 경우|그러나|하지만)")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers(s: str) -> set[str]:
    # '①'은 '제1항'이다. 앞뒤 숫자와 붙지 않게 띄워서 바꾼다
    s = re.sub("[①-⑳]", lambda m: f" {ord(m.group()) - 0x245F} ", s)
    return {n.replace(",", "") for n in _NUM.findall(s)}


def _to_lines(content) -> list[Line]:
    """text 블록을 이어 붙여 줄로 나누고, 각 줄에 걸친 블록의 인용을 모은다."""
    lines = [Line("")]
    for b in content:
        if b.type != "text":
            continue
        refs = [(c.search_result_index, c.start_block_index, c.end_block_index)
                for c in (b.citations or []) if c.type == "search_result_location"]
        for i, part in enumerate(b.text.split("\n")):
            if i:
                lines.append(Line(""))
            lines[-1].text += part
            if part.strip():
                lines[-1].refs += [r for r in refs if r not in lines[-1].refs]
    for ln in lines:
        ln.text = ln.text.strip()
    return [ln for ln in lines if ln.text]


def _supported(line: Line, sources: list[Source]) -> bool:
    if not line.refs:
        return False
    quoted = ""
    for si, a, b in line.refs:
        if not (0 <= si < len(sources) and 0 <= a < b <= len(sources[si].blocks)):
            return False
        c = sources[si].chunk
        quoted += " ".join([c.article_no, c.title, c.heading, *sources[si].blocks[a:b], ""])
    return _numbers(line.text) <= _numbers(quoted)


def check(content, sources: list[Source]) -> Answer:
    lines = _to_lines(content)
    partial = any(ln.text == PARTIAL for ln in lines)
    body = [ln for ln in lines if ln.text not in (NO_ANSWER, PARTIAL)]
    kept: list[Line] = []
    prev_ok = True
    for ln in body:
        # 앞 문장이 버려졌으면 거기 딸린 단서도 버린다 — 단서만 남으면 뜻이 뒤집힌다
        prev_ok = _supported(ln, sources) and (prev_ok or not _FOLLOWS.match(ln.text))
        if prev_ok:
            kept.append(ln)
    return Answer(kept, sources, dropped=len(body) - len(kept), partial=partial and bool(kept))


# ── 실행 ─────────────────────────────────────────────────────────────────

def answer(index, query: str, on_date: str, k: int = 5, client=None) -> Answer:
    """on_date('YYYYMMDD')에 시행 중인 조문만 근거로 쓴다."""
    sources = [gather_source(index, c) for _, c in index.search(query, k=k, on_date=on_date)]
    if not sources:
        return Answer([], [])           # 근거가 없으면 모델을 부르지 않는다
    if client is None:
        client = _client()
    msg = _call(client, _request(query, sources))
    if msg.stop_reason == "refusal":
        raise GenerationError("Claude가 답변을 거절했습니다.")
    if msg.stop_reason != "end_turn":   # 잘린 답은 단서("다만 …")가 빠졌을 수 있다
        raise GenerationError(f"답변이 끝까지 만들어지지 않았습니다 (stop_reason={msg.stop_reason}).")
    return check(msg.content, sources)


def _client():
    try:
        import anthropic
    except ImportError:
        raise GenerationError("anthropic 패키지가 없습니다: pip install anthropic") from None
    return anthropic.Anthropic()


def _call(client, request: dict):
    import anthropic
    try:
        with client.beta.messages.stream(**request) as stream:
            return stream.get_final_message()
    except anthropic.AuthenticationError:
        raise GenerationError("Claude API 인증에 실패했습니다. 로그인이나 API 키를 확인하세요.") from None
    except anthropic.RateLimitError:
        raise GenerationError("Claude API 사용량 제한에 걸렸습니다. 잠시 뒤 다시 시도하세요.") from None
    except anthropic.APIStatusError as e:
        raise GenerationError(f"Claude API 오류 {e.status_code}: {e.message}") from None
    except anthropic.APIConnectionError:
        raise GenerationError("Claude API에 연결하지 못했습니다.") from None
    except (anthropic.AnthropicError, TypeError) as e:
        # 인증 정보가 아예 없으면 SDK가 요청 전에 예외를 낸다
        raise GenerationError(f"Claude API 인증 정보가 없습니다. README의 '답변 생성' 참조 ({e})") from None


def ref_numbers(ans: Answer) -> dict[tuple[int, int, int], int]:
    """인용 → 화면에 찍을 번호. 답에 나온 순서대로 매긴다."""
    nums: dict[tuple[int, int, int], int] = {}
    for ln in ans.lines:
        for r in ln.refs:
            nums.setdefault(r, len(nums) + 1)
    return nums


def quote(ans: Answer, ref: tuple[int, int, int]) -> str:
    si, a, b = ref
    return " ".join(_clean(x) for x in ans.sources[si].blocks[a:b])


def dropped_note(ans: Answer) -> str:
    note = f"근거를 확인할 수 없는 문장 {ans.dropped}개를 버렸습니다."
    return note + (" 예외나 단서가 빠졌을 수 있으니 원문을 확인하세요." if ans.lines else "")


def render(ans: Answer, on_date: str) -> str:
    out: list[str] = []
    if not ans.lines:
        out.append(NO_ANSWER)
        if ans.dropped:
            out.append(f"⚠ {dropped_note(ans)}")
        if ans.sources:
            out += ["", "찾은 조문 (답의 근거로 쓰지 않음)"]
            out += [f"  · {s.citation}" for s in ans.sources]
        return "\n".join(out)

    nums = ref_numbers(ans)
    for ln in ans.lines:
        marks = "".join(f"[{nums[r]}]" for r in ln.refs)
        out.append(f"{ln.text} {marks}")
    if ans.partial:
        out.append(PARTIAL)
    if ans.dropped:
        out.append(f"⚠ {dropped_note(ans)}")
    out += ["", "근거 (원문)"]
    for ref, n in nums.items():
        out.append(f"  [{n}] {ans.sources[ref[0]].citation}")
        out.append(f"      “{quote(ans, ref)}”")
    out += ["", f"기준일 {on_date}에 시행 중인 조문만 봤습니다. 판정이 아니라 조문 안내입니다."]
    return "\n".join(out)
