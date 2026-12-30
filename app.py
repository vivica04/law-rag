# -*- coding: utf-8 -*-
"""
app.py — 질문을 넣으면 답과 근거 조문을 나란히 보여주는 화면

    streamlit run app.py

검색은 law_rag.py, 답변과 근거 검사는 generate.py가 한다. 여기서는 보여주기만 한다.
"""
from __future__ import annotations

import html
import re
from datetime import date, datetime

import streamlit as st

import generate as G
import law_rag as L


class LoadError(RuntimeError):
    """색인을 온전히 만들지 못했다. 빠진 조문이 '없다'로 보이므로 답하지 않는다."""


@st.cache_resource(ttl="1d", show_spinner="법제처에서 조문을 불러오는 중입니다. 처음 한 번만 걸립니다.")
def load_index() -> L.LawIndex:
    # 예외는 캐시되지 않으므로 새로고침하면 다시 시도한다
    if not L.LAW_API_OC:
        raise LoadError("`LAW_API_OC`가 설정되지 않았습니다. `.env.example`을 참고해 `.env`를 만드세요.")
    try:
        index = L.build(L.TARGETS)
    except SystemExit:                  # 메시지에 OC가 들어 있어 화면에 내보내지 않는다
        raise LoadError("법제처에서 조문을 하나도 받지 못했습니다. open.law.go.kr에 "
                          "이 컴퓨터의 IP가 등록되어 있는지 확인하세요.") from None
    if index.failures:
        raise LoadError("일부 법령을 불러오지 못했습니다: " + ", ".join(index.failures)
                          + ". 잠시 뒤 새로고침하세요.")
    return index


def esc(s: str) -> str:
    """조문의 *, ~, [ ] 등이 마크다운 서식으로 바뀌지 않게 한다."""
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~$:])", r"\\\1", s)


_BOX = re.compile("[─-╿]")


def has_table(raw: str) -> bool:
    return "│" in raw or "┃" in raw


def table_html(raw: str) -> str:
    """
    선 문자로 그린 별표를 HTML 표로 바꾼다. 원문의 한 줄이 표의 한 줄이다 — 칸별로 글을 모으면
    과태료 100·200·300이 어느 위반행위의 금액인지 알 수 없게 된다.
    칸이 모자란 줄은 마지막 칸을 넓힌다. 300이 '1차 위반' 칸에만 놓이면 뜻이 달라진다.
    """
    rows: list[tuple[list[str], int | None]] = []   # (칸, 이 칸부터 위에 선을 긋는다)
    line_from: int | None = 0
    for ln in raw.split("\n"):
        if re.match(r"\s*[│┃]", ln):
            cells = re.split("[│┃]", re.sub(r"^\s*[│┃]|[│┃]\s*$", "", ln))
            ruled = [i for i, c in enumerate(cells) if re.search("[─━]", c)]
            cells = [_BOX.sub("", c).strip() for c in cells]
            if not ruled or any(cells):             # 가로줄과 글이 같은 줄에 있을 수 있다
                rows.append((cells, line_from))
                line_from = None
            if ruled:
                line_from = ruled[0]
        else:
            line_from = 0
            text = _BOX.sub("", ln).strip()
            if text:
                rows.append(([text], None))
    width = max((len(c) for c, _ in rows), default=1)
    out = []
    for cells, start in rows:
        tds = ""
        for i, c in enumerate(cells):
            span = width - len(cells) + 1 if i == len(cells) - 1 else 1
            top = ' class="top"' if start is not None and i >= start else ""
            tds += f'<td colspan="{span}"{top}>{html.escape(c)}</td>'
        out.append(f"<tr>{tds}</tr>")
    return f'<div class="law-table"><table>{"".join(out)}</table></div>'


STYLE = """<style>
.law-table { overflow-x: auto; }
.law-table table { border-collapse: collapse; width: 100%; font-size: 0.875rem; }
.law-table td { border: 0 solid rgba(128, 128, 128, 0.35); border-width: 0 1px; padding: 0 0.5rem; vertical-align: top; }
.law-table td.top { border-top-width: 1px; padding-top: 0.35rem; }
[data-testid="InputInstructions"] { display: none; }
</style>"""


def full_text(source: G.Source, label: str) -> None:
    with st.expander(label):
        raw = "\n".join(source.blocks)
        if has_table(raw):
            st.html(table_html(raw))
        else:
            st.code(raw, language=None, wrap_lines=True)


def show_answer(ans: G.Answer) -> None:
    left, right = st.columns([5, 6], gap="large")
    nums = G.ref_numbers(ans)

    with left:
        st.subheader("답")
        if not ans.lines:
            st.info(G.NO_ANSWER)
        for ln in ans.lines:
            marks = "".join(f"[{nums[r]}]" for r in ln.refs)
            st.markdown(f"{esc(ln.text)} **{esc(marks)}**")
        if ans.partial:
            st.info(G.PARTIAL)
        if ans.dropped:
            st.warning(G.dropped_note(ans))

    with right:
        if not ans.lines:
            st.subheader("찾은 조문")
            st.caption("답의 근거로 쓰지 않았습니다." if ans.sources else "검색된 조문이 없습니다.")
            for s in ans.sources:
                full_text(s, esc(s.citation))
            return
        st.subheader("근거 조문")
        for si in dict.fromkeys(si for si, _, _ in nums):
            s = ans.sources[si]
            with st.container(border=True):
                st.markdown(f"**{esc(s.citation)}**")
                for ref, n in nums.items():
                    if ref[0] == si:
                        raw = "\n".join(s.blocks[ref[1]:ref[2]])
                        if has_table(raw):      # 한 줄로 이으면 칸이 섞여 읽을 수 없다
                            st.markdown(f"**\\[{n}\\]**")
                            st.html(table_html(raw))
                        else:
                            st.markdown(f"**\\[{n}\\]** {esc(G.quote(ans, ref))}")
                full_text(s, "앞뒤 원문까지 보기")


def main() -> None:
    st.set_page_config(page_title="법령 조문 찾기", page_icon="📖", layout="wide")
    st.html(STYLE)
    st.title("법령 조문 찾기")
    try:
        index = load_index()
    except LoadError as e:
        st.error(str(e))
        st.stop()

    st.caption(f"찾는 범위: {', '.join(L.TARGETS)}. 다른 법령과 법률·시행규칙은 들어 있지 않습니다.")
    first = datetime.strptime(L.covered_from(index.chunks), "%Y%m%d").date()
    with st.form("ask"):
        q_col, d_col = st.columns([4, 1])
        query = q_col.text_input("질문", placeholder="예: 옥상 난간 높이 기준", max_chars=300)
        day = d_col.date_input("기준일", value=max(date.today(), first), min_value=first,
                               format="YYYY-MM-DD",
                               help=f"이 날 시행 중인 조문만 봅니다. 색인한 판으로는 {first}부터 답할 수 "
                                    "있습니다. 부칙의 기준은 보통 허가 신청일(심의 포함)입니다.")
        asked = st.form_submit_button("찾기", type="primary")
    st.caption("질문과 찾은 조문은 Claude API로 전송되고, 질문마다 요금이 듭니다.")

    if asked:
        st.session_state.pop("result", None)
        if not query.strip():
            st.warning("질문을 입력하세요.")
        else:
            try:
                with st.spinner("조문을 찾아 답을 쓰는 중입니다."):
                    ans = G.answer(index, query.strip(), on_date=day.strftime("%Y%m%d"))
                st.session_state["result"] = (query.strip(), day, ans)
            except G.GenerationError as e:
                st.error(f"답을 만들지 못했습니다. 조문에 답이 없다는 뜻은 아닙니다. {esc(str(e))}")

    if "result" in st.session_state:
        asked_q, asked_day, ans = st.session_state["result"]
        st.divider()
        st.markdown(f"**{esc(asked_q)}**")
        show_answer(ans)
        st.caption(f"{asked_day}에 시행 중인 조문만 봤습니다. 판정이 아니라 조문 안내입니다.")


if __name__ == "__main__":
    main()
