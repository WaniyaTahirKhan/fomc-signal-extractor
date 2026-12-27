from sigx.extract import Evidence, Extraction
from sigx.ingest import Chunk, Doc, chunk_doc
from sigx.retrieval import Hit
from sigx.textnorm import numbers_in, question_months
from sigx.verify import verify

PAD = "Economic activity is expanding. "
TEXT = PAD + ("The Committee decided to raise the target range for the federal funds rate by 1/4 percentage point "
              "to 4 to 4-1/4 percent. Voting against this action was Beth M. Hammack, who preferred no change.")
HITS = [Hit(Chunk("s#0", "s", "statement", "2026-12-09", 100, 100 + len(TEXT), TEXT), 5.0)]
Q = "What range did the FOMC set at its December 2026 meeting?"
RATE = "The Committee decided to raise the target range for the federal funds rate by 1/4 percentage point to 4 to 4-1/4 percent."
VOTE = "Voting against this action was Beth M. Hammack, who preferred no change."


def ex(quote=RATE, numbers=(4, 4.25), names=(), action="not_applicable", answer="4 to 4.25 percent", ok=True, source=1):
    return Extraction(evidence=[Evidence(source=source, quote=quote)], answerable=ok, action=action,
                      numbers=list(numbers), names=list(names), answer=answer)


def reasons(e, q=Q):
    return verify(q, e, HITS).reasons


def test_accepts_grounded_signal_with_document_offsets():
    v = verify(Q, ex(action="raise"), HITS)
    assert v.accepted
    c = v.citations[0]
    assert TEXT[c.start - 100:c.end - 100] == c.quote == RATE


def test_typographic_differences_do_not_matter():
    assert verify(Q, ex(quote=RATE.replace("-", "–").replace(" the ", "  the ").upper()), HITS).accepted


def test_wrong_source_number_is_repaired():
    assert verify(Q, ex(source=9), HITS).accepted


def test_rejects_altered_quote():
    assert "quote_not_in_source" in reasons(ex(quote=RATE.replace("4-1/4", "4-1/2")))


def test_rejects_number_missing_from_quote():
    assert "number_not_in_quote" in reasons(ex(numbers=(4, 4.5)))


def test_rejects_number_that_only_appears_in_prose_answer():
    assert "answer_number_not_in_quote" in reasons(ex(answer="4 to 4.25 percent, up 0.75"))


def test_rejects_unsupported_name_and_accepts_supported_one():
    assert "name_not_in_quote" in reasons(ex(quote=VOTE, numbers=(), names=["Powell"], answer="Powell"))
    assert verify(Q, ex(quote=VOTE, numbers=(), names=["Beth M. Hammack"], answer="Hammack"), HITS).accepted


def test_rejects_wrong_action():
    assert "action_not_in_quote" in reasons(ex(action="lower"))


def test_rejects_verbatim_quote_from_wrong_meeting():
    assert "wrong_meeting" in reasons(ex(), "What range did the FOMC set at its December 2025 meeting?")


def test_rejects_true_fact_about_a_different_rate():
    q = "What interest rate on reserve balances was set at the December 2026 meeting?"
    assert "wrong_attribute" in reasons(ex(), q)


def test_abstains_on_model_abstention_bad_schema_and_empty_signal():
    assert reasons(ex(ok=False)) == ["model_abstained"]
    assert reasons(None) == ["schema_invalid"]
    assert reasons(ex(numbers=())) == ["empty_signal"]


def test_trivially_short_quote_is_not_evidence():
    assert not verify(Q, ex(quote="4-1/4 percent"), HITS).accepted


def test_number_parsing():
    assert numbers_in("3-1/2 to 3-3/4 percent, by 1/4 point") == {3.5, 3.75, .25}
    assert numbers_in("4‑½ to 4¾, or ¼") == {4.5, 4.75, .25}
    assert numbers_in("$1,160.5 billion") == {1160.5}
    assert numbers_in("effective December 10, 2026, at 4.15 percent") == {4.15}
    assert numbers_in("in May 2024 it was 2.") == {2.0}


def test_question_months():
    assert question_months("on December 9, 2026?") == {"2026-12"}
    assert question_months("the March 2023 meeting") == {"2023-03"}
    assert question_months("in general") == set()


def test_chunks_are_exact_slices_that_cover_the_document():
    d = Doc("d", "minutes", "2026-01-01", "", "\n".join(f"Sentence {i} by Jerome H. Powell. Next one." for i in range(200)))
    cs = chunk_doc(d, 300)
    assert all(c.text == d.text[c.start:c.end] for c in cs)
    assert cs[0].start == 0 and cs[-1].end == len(d.text)
    assert all(b.start <= a.end + 1 for a, b in zip(cs, cs[1:]))
