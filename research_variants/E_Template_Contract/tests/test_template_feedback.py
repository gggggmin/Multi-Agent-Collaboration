from collections import Counter
from template_feedback_study import dispatch,make_batch,permute_labels

def test_placebo_keeps_all_data_except_the_family():
    rows = make_batch(31020,1.5)
    placebo = permute_labels(rows,31020)
    assert any(t["family"]!=p["family"] for t,p in zip(rows,placebo,strict=True))
    assert Counter((r["diagnosis"]["category"],r["family"]) for r in rows)==Counter(
        (r["diagnosis"]["category"],r["family"]) for r in placebo)
    for row,shuffled in zip(rows,placebo,strict=True):
        assert row=={**shuffled,"family":row["family"]}

def test_ablation_cannot_use_template_labels():
    rows = make_batch(31020,1.5)
    placebo = permute_labels(rows,31020)
    assert dispatch(rows,6,31020,share=False)==dispatch(placebo,6,31020,share=False)
    assert dispatch(rows,0,31020,share=False)[1]==[]
