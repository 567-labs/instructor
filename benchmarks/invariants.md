# Invariants behind the streaming and citation optimizations

Run the checks from the root of this checkout.

```sh
uv run --script scripts/check_invariants.py
uv run --frozen --all-extras pytest tests/v2/test_regression_properties.py
PYTHONPATH=. uv run --frozen python benchmarks/citations_and_models.py
```

The first command uses an isolated Z3 dependency. Each query asks for a state
satisfying the premises and violating the conclusion. The script fails on a
satisfiable query, an unknown result, or a timeout. The queries cover the
mathematical models below. Hypothesis separately exercises the Python
implementation. Neither check verifies Python, Pydantic, jiter, or regex.

## Citation search

For a nonempty quote of length `n`, an exact match has zero edits. Both a
case-sensitive literal regex and `str.find` select its first occurrence. The
following proof assumes the fuzzy matcher uses unit insertions, deletions and
substitutions on the original Unicode code points, without transpositions or
normalization.

Let `k = min(errs, n // 3)`. If there is no exact match and `k <= 0`, the
search fails. Otherwise, partition the first `(k+1)w` code points into
`k+1` disjoint half-open intervals of width `w = n // (k+1)`.

1. Z3 checks that the intervals fit in the quote and `w >= 1`.
2. In the edit alignment, each deletion or substitution affects one original
   position. An insertion splits a block only in its interior. Z3 checks that
   a position cannot disrupt two disjoint intervals.
3. Initially all `k+1` blocks are intact. Z3 checks the induction step from
   at least `k+1-m` intact blocks after `m` edits to at least `k-m` after
   the next edit. At least one survives any alignment of cost at most `k`.
4. An intact block appears contiguously in the matched span. Z3 also checks
   that the matched span has length at least `n-k`.

Failure of either necessary condition rules out every permitted match. When
a candidate survives, the implementation still searches in increasing edit
order with the existing regex engine. The differential property compares
spans, including ties, against the previous search.

## Streaming controls

After removing C0 controls, an ASCII fragment containing neither a backslash
nor DEL needs no further character removal. Only unescaped quotes change the
in-string state. An incoming escape implies the scanner is inside a string.
It consumes the first surviving character and cannot recur in this fragment.

With zero characters consumed, the quote count is zero and the state is
unchanged. Z3 checks that one lexical transition preserves the invariant
`inside = initial_inside XOR (unescaped_quote_count mod 2)`. By induction,
counting quotes after the escaped position gives the same final state as a
character loop. Empty fragments must retain the incoming escape. Other
fragments still use the character loop.

## JSON extraction

In `_last_json_span`, a failed decode is charged the entire remaining suffix.
A successful decode is charged its consumed span. Starting with zero charged
and `16n` left, Z3 checks that every admitted step advances the cursor,
preserves the sum and never makes the balance negative. This bounds the
sum of charged character counts. It assumes the decoder returns an end
position within the input and after the opener. It says nothing about the
decoder's internal complexity or the cost of user validators.

## Counterexamples on b01fff4e

| Proposed invariant | Counterexample | Behavior after the change |
| --- | --- | --- |
| An incomplete object cannot trigger root validation. | `{"":0,"x":1` marked the empty path complete. | Only a successful strict parse sets the root flag. |
| A completed snapshot is validated once. | A one-chunk object ran its validator again when the generator was exhausted. | The completed snapshot is validated before yielding. Exhaustion does no additional validation. |
| Building missing required children terminates. | For a model with required `child: "Cycle"`, the fragment `{` raised `RecursionError`. | A repeated missing ancestor ends the placeholder chain with `None`. |
| A repeated child type is converted once within a parent. | Two fields of the same model type produced distinct wrappers. | A parent-local dictionary shares the wrapper among siblings. |

Local sharing assumes a nested model's definition stays fixed during one
conversion. For a two-child hierarchy with the same child type on each side,
the number of wrapper constructions changes from `2^(d+1)-1` to `d+1`
at depth `d`. Separate top-level conversions remain independent.
The optional-model cache is bounded at 256 entries. Ordinary streams can
validate or construct from the original model directly.

## Limits

- Flattened field paths still collide. A literal key `a.b` and nested key
  `b` under `a` have the same path. The empty field can still appear as
  `""` in the path set. Use `is_root_complete()` to query the root.
- A separate chunk of trailing whitespace can yield another complete
  snapshot. The validation guarantee applies per snapshot.
- The citation filter can still fall back to an expensive fuzzy search.
- Hypothesis docstrings identify individual behaviors associated with commits.
  A link establishes neither exhaustive coverage of a multi-fix commit nor
  a proof. Live provider behavior and external API latency remain untested.
