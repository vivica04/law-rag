# -*- coding: utf-8 -*-
"""생성 단계의 근거 검사. 네트워크·API 키 없이 돈다: python3 -m unittest -v"""
import unittest
from types import SimpleNamespace as NS

import generate as G
from law_rag import Chunk, LawIndex


def chunk(no, text, date="20260101", kind="조문", title="", heading="", doc="1", law="테스트법 시행령"):
    return Chunk(doc_id=f"{doc}:{no}", law_name=law, enforce_date=date, promulgation_no="1",
                 kind=kind, article_no=no, title=title, text=text, heading=heading)


def cite(i, a=0, b=1):
    return NS(type="search_result_location", search_result_index=i, start_block_index=a, end_block_index=b)


def text(t, *cites):
    return NS(type="text", text=t, citations=list(cites) or None)


class FakeClient:
    """client.beta.messages.stream(...) 흉내. 요청을 기록한다."""
    def __init__(self, content=(), stop="end_turn"):
        self.requests, self._msg = [], NS(content=list(content), stop_reason=stop)
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **kw):
        self.requests.append(kw)
        return self

    def __enter__(self): return self
    def __exit__(self, *a): return False
    def get_final_message(self): return self._msg


IDX = LawIndex([chunk("제1조", "제1조(소화기) 소화기의 내용연수는 10년으로 한다.", title="소화기"),
                chunk("제2조", "제2조(조경) 조경 면적은 200제곱미터로 한다.", title="조경")])


def ask(content, q="소화기 내용연수", stop="end_turn", idx=IDX):
    c = FakeClient(content, stop)
    return G.answer(idx, q, "20261230", client=c), c


class Grounding(unittest.TestCase):
    def test_no_hit_never_calls_model(self):
        a, c = ask([text("지어낸 답")], q="xyz")
        self.assertEqual((a.lines, c.requests), ([], []))
        self.assertTrue(G.render(a, "20261230").startswith(G.NO_ANSWER))

    def test_only_found_articles_are_sent(self):
        _, c = ask([text(G.NO_ANSWER)])
        blocks = c.requests[0]["messages"][0]["content"]
        self.assertEqual([b["source"] for b in blocks if b["type"] == "search_result"], ["1:제1조"])
        self.assertNotIn("조경", str(blocks))

    def test_model_says_none(self):
        a, _ = ask([text(G.NO_ANSWER)])
        self.assertEqual((a.lines, a.dropped), ([], 0))

    def test_cited_line_is_kept_with_our_own_text(self):
        a, _ = ask([text("내용연수는 "), text("10년이다.", cite(0))])
        out = G.render(a, "20261230")
        self.assertIn("내용연수는 10년이다. [1]", out)
        self.assertIn("“제1조(소화기) 소화기의 내용연수는 10년으로 한다.”", out)
        self.assertIn("테스트법 시행령 제1조(소화기) [시행 20260101", out)

    def test_uncited_line_is_dropped_and_reported(self):
        a, _ = ask([text("10년이다.", cite(0)), text("\n연장하려면 성능검사를 받는다.")])
        self.assertEqual((len(a.lines), a.dropped), (1, 1))
        self.assertIn("1개를 버렸습니다", G.render(a, "20261230"))

    def test_number_not_in_quote_is_dropped(self):
        a, _ = ask([text("내용연수는 15년이다.", cite(0))])
        self.assertEqual((a.lines, a.dropped), ([], 1))
        self.assertTrue(G.render(a, "20261230").startswith(G.NO_ANSWER))

    def test_circled_number_is_the_paragraph_number(self):
        idx = LawIndex([chunk("제40조", "① 난간은 높이 1.2미터 이상으로 한다.", title="난간")])
        a, _ = ask([text("제40조제1항에 따라 1.2미터 이상이다.", cite(0))], q="난간", idx=idx)
        self.assertEqual(len(a.lines), 1)
        a, _ = ask([text("제40조제2항에 따라 1.2미터 이상이다.", cite(0))], q="난간", idx=idx)
        self.assertEqual(a.lines, [])

    def test_exception_does_not_survive_its_dropped_rule(self):
        a, _ = ask([text("15년이다.", cite(0)), text("\n다만 예외가 있다.", cite(0)), text("\n10년이다.", cite(0))])
        self.assertEqual(([x.text for x in a.lines], a.dropped), (["10년이다."], 2))

    def test_out_of_range_citation_is_dropped(self):
        for bad in (cite(9), cite(0, 0, 99), cite(0, 1, 1)):
            self.assertEqual(ask([text("10년이다.", bad)])[0].lines, [])

    def test_partial(self):
        a, _ = ask([text("10년이다.", cite(0)), text("\n" + G.PARTIAL)])
        self.assertTrue(a.partial)
        self.assertIn(G.PARTIAL, G.render(a, "20261230"))

    def test_refusal_and_truncation_are_errors_not_none(self):
        for stop in ("refusal", "max_tokens"):
            with self.assertRaises(G.GenerationError):
                ask([text("10년이다.", cite(0))], stop=stop)


class Sources(unittest.TestCase):
    def test_all_parts_of_the_same_item_are_sent(self):
        h = "다. 옥내소화전설비를 설치해야 하는 특정소방대상물"
        idx = LawIndex([chunk("[별표 4]", h + "\n1) 연면적 3천㎡ 이상", kind="별표", heading=h, doc="1:별표4#1"),
                        chunk("[별표 4]", "2) 터널", kind="별표", heading=h, doc="1:별표4#2"),
                        chunk("[별표 4]", "라. 다른 설비", kind="별표", doc="1:별표4#3")])
        for c, i in zip(idx.chunks, (1, 2, 3)):
            c.doc_id = f"1:별표4#{i}"
        s = G.gather_source(idx, idx.chunks[1])
        self.assertEqual(s.blocks, [h, "1) 연면적 3천㎡ 이상", "2) 터널"])

    def test_table_rows_are_units(self):
        t = "┌──┬──┐\n│1. 가│설명 │\n│    │계속 │\n├──┼──┤\n│2. 나│설명2│\n└──┴──┘"
        u = [G._clean(x) for x in G.split_units(t)]
        self.assertEqual(u, ["1. 가 설명 계속", "2. 나 설명2"])

    def test_table_fragment_gets_header_and_unit(self):
        head = "(단위: 만원)\n┌──┬──┐\n│위반행위│과태료 금액│\n│    ├──┤\n│    │1차 │\n├──┼──┤"
        idx = LawIndex([chunk("[별표 9]", "과태료 기준\n" + head + "\n│가. 하나│100│", kind="별표", title="과태료"),
                        chunk("[별표 9]", "├──┼──┤\n│나. 둘│300│\n└──┴──┘\n비고", kind="별표", title="과태료 (2부)"),
                        chunk("[별표 9]", "1. 표 밖의 글", kind="별표", title="과태료 (3부)")])
        for i, c in enumerate(idx.chunks, 1):
            c.doc_id = f"1:별표9#{i}"
        s = G.gather_source(idx, idx.chunks[1])
        self.assertEqual(G._clean(s.blocks[0]), "(단위: 만원) 위반행위 과태료 금액 1차")
        self.assertNotIn("100", "".join(s.blocks))
        self.assertEqual(G.gather_source(idx, idx.chunks[2]).blocks, ["1. 표 밖의 글"])
        self.assertEqual(sum("단위" in b for b in G.gather_source(idx, idx.chunks[0]).blocks), 1)
        self.assertNotIn("(2부)", s.citation)

    def test_table_row_cut_between_fragments_is_joined(self):
        idx = LawIndex([chunk("[별표 6]", "┌──┬──┐\n│구분│설비│\n├──┼──┤\n│가. 하나│옥내소화전│\n├──┼──┤\n│나. 둘│연결살수설비 및 연│",
                              kind="별표", title="면제"),
                        chunk("[별표 6]", "│    │결송수관설비│\n├──┼──┤\n│다. 셋│옥외소화전│\n└──┴──┘\n비고", kind="별표", title="면제 (2부)")])
        for i, c in enumerate(idx.chunks, 1):
            c.doc_id = f"1:별표6#{i}"
        first, second = ("\n".join(G.gather_source(idx, c).blocks) for c in idx.chunks)
        self.assertIn("결송수관설비", first)
        self.assertNotIn("다. 셋", first)
        self.assertIn("나. 둘", second)
        self.assertNotIn("가. 하나", second)
        self.assertEqual(second.count("구분"), 1)

    def test_on_date_uses_version_in_force(self):
        idx = LawIndex([chunk("제1조", "소화기 옛날", "20200101", doc="a"),
                        chunk("제1조", "소화기 현행", "20250101", doc="b"),
                        chunk("제1조", "소화기 소화기 소화기 미래", "20270101", doc="c")])
        for day, want in (("20261230", "현행"), ("20210101", "옛날"), ("20270101", "미래")):
            hits = idx.search("소화기", on_date=day)
            self.assertEqual(len(hits), 1)
            self.assertIn(want, hits[0][1].text)
        self.assertEqual(idx.search("소화기", on_date="20190101"), [])


if __name__ == "__main__":
    unittest.main()
