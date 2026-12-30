# -*- coding: utf-8 -*-
"""웹 화면. 법제처와 Claude를 가짜로 바꿔 네트워크 없이 돈다."""
import unittest
from datetime import date
from unittest.mock import patch

import generate as G
import law_rag as L
from test_generate import FakeClient, chunk, cite, text

try:
    import streamlit as st
    from streamlit.testing.v1 import AppTest
except ImportError:
    raise unittest.SkipTest("streamlit이 없다") from None


def index(failures=()):
    idx = L.LawIndex([chunk("제40조", "① 난간은 높이 1.2미터 이상으로 한다. *별표* [가]", title="난간")])
    idx.failures = list(failures)
    return idx


class App(unittest.TestCase):
    def run_app(self, content=(), q="난간 높이", stop="end_turn", build=None, submit=True):
        st.cache_resource.clear()
        client = FakeClient(content, stop)
        with patch.object(L, "LAW_API_OC", "비밀ID"), patch.object(G, "_client", lambda: client), \
             patch.object(L, "build", build or (lambda *_: index())):
            at = AppTest.from_file("app.py", default_timeout=30).run()
            if submit:
                at.text_input[0].input(q)
                at.button[0].click().run()
        self.assertFalse(at.exception)
        self.client = client
        self.page = "\n".join(e.value for k in ("markdown", "info", "warning", "error", "caption", "subheader", "code")
                              for e in getattr(at, k))
        return at

    def test_answer_and_quoted_source_are_shown(self):
        self.run_app([text("1.2미터 이상이다.", cite(0))])
        self.assertIn(r"1\.2미터 이상이다\. **\[1\]**", self.page)
        self.assertIn(r"**\[1\]** ① 난간은 높이 1\.2미터 이상으로 한다\. \*별표\* \[가\]", self.page)
        self.assertIn("근거 조문", self.page)

    def test_table_quote_keeps_its_columns(self):
        row = "│4. 자체소방대    │옥내소화전설비│\n│가 설치된 사무실│연결살수설비  │"
        idx = L.LawIndex([chunk("[별표 6]", row, kind="별표", title="면제")])
        idx.failures = []
        at = self.run_app([text("생략할 수 있다.", cite(0))], q="옥내소화전설비", build=lambda *_: idx)
        table = [e.proto.body for e in at.get("html") if "<table>" in e.proto.body][0]
        self.assertIn("4. 자체소방대", table)
        self.assertIn("연결살수설비", table)

    def test_no_answer_marks_articles_as_unused(self):
        self.run_app([text(G.NO_ANSWER)])
        self.assertIn(G.NO_ANSWER, self.page)
        self.assertIn("답의 근거로 쓰지 않았습니다", self.page)
        self.assertNotIn("근거 조문", self.page)

    def test_failure_is_not_shown_as_no_answer(self):
        self.run_app([text("1.2미터", cite(0))], stop="max_tokens")
        self.assertIn("답이 없다는 뜻은 아닙니다", self.page)
        self.assertNotIn(G.NO_ANSWER, self.page)

    def test_model_is_called_only_on_submit(self):
        self.run_app(submit=False)
        self.assertEqual(self.client.requests, [])
        self.run_app(q="  ")
        self.assertEqual(self.client.requests, [])

    def test_incomplete_index_refuses_to_answer(self):
        at = self.run_app(build=lambda *_: index(["건축법 시행령"]), submit=False)
        self.assertIn("건축법 시행령", at.error[0].value)
        self.assertEqual(len(at.text_input), 0)

    def test_api_id_never_reaches_the_page(self):
        def fail(*_): raise SystemExit("현재 OC: 비밀ID")
        self.run_app(build=fail, submit=False)
        self.assertNotIn("비밀ID", self.page)

    def test_date_cannot_go_before_the_index(self):
        at = self.run_app(submit=False)
        self.assertEqual(at.date_input[0].min, date(2026, 1, 1))


class Table(unittest.TestCase):
    @staticmethod
    def lines(raw):
        import re
        import app
        return [re.findall(r'<td colspan="(\d+)"[^>]*>(.*?)</td>', r) for r in app.table_html(raw).split("<tr>")[1:]]

    def test_amount_stays_beside_its_violation(self):
        got = self.lines("├─┼─┤\n│1) 고장난 경우│   │\n│   방치       │100│\n│              │   │\n│2) <미설치>   │300│\n└─┴─┘")
        self.assertEqual(got, [[("1", "1) 고장난 경우"), ("1", "")], [("1", "방치"), ("1", "100")],
                               [("1", ""), ("1", "")], [("1", "2) &lt;미설치&gt;"), ("1", "300")]])

    def test_merged_amount_spans_every_violation_column(self):
        got = self.lines("(단위: 만원)\n┌─┬─┐\n│위반행위│금액│\n│    ├─┬─┤\n│    │1차│2차│\n├─┼─┴─┤\n│가. 하나│300│\n└─┴─┘")
        self.assertEqual(got[0], [("3", "(단위: 만원)")])
        self.assertEqual(got[-2:], [[("1", ""), ("1", "1차"), ("1", "2차")], [("1", "가. 하나"), ("2", "300")]])


class Coverage(unittest.TestCase):
    def test_edition_counts_from_its_last_article(self):
        cs = [chunk("제1조", "가", "20241231", doc="예정"), chunk("제2조", "나", "20270101", doc="예정"),
              chunk("제1조", "가", "20261002", doc="현행"), chunk("제1조", "가", "20261112", law="다른법")]
        self.assertEqual(L.covered_from(cs), "20261112")
        self.assertEqual(L.covered_from(cs[:3]), "20261002")
