"""Explore bundled validation results with streamlit run examples/evals/dashboard.py."""

from collections import Counter
from pathlib import Path

import streamlit as st
from stats_dict import stats_dict


def show(key: str, rows: list[str]) -> None:
    summary = stats_dict[key]
    counts, lookup = summary["counter"], summary["_reverse_lookup"]
    if not isinstance(counts, Counter) or not isinstance(lookup, dict):
        raise ValueError(f"Missing counters or record indices for {key}")
    st.subheader(key)
    st.json({k: v for k, v in summary.items() if isinstance(v, (int, float))})
    st.bar_chart(
        {"value": [str(x) for x in counts], "count": list(counts.values())},
        x="value",
        y="count",
    )
    selected = set(st.multiselect("View matching samples", list(counts), key=key))
    indices: set[int] = set()
    for value, matches in lookup.items():
        if value in selected and isinstance(matches, list):
            indices.update(matches)
    if indices:
        st.code("\n".join(rows[i] for i in sorted(indices)))


rows = Path(__file__).with_name("test.jsonl").read_text(encoding="utf-8").splitlines()
st.title("Structured output evaluation")
if st.sidebar.selectbox("View", ["Validation", "Fields"]) == "Validation":
    for key in stats_dict:
        if key.startswith("_"):
            show(key, rows)
else:
    field = st.selectbox("Field", [k for k in stats_dict if not k.startswith("_")])
    if field is not None:
        show(field, rows)
