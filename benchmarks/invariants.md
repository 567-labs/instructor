# Invariants and counterexamples for Instructor 2.0

Run the checks from the root of this checkout.

```sh
uv run --script scripts/check_invariants.py
uv run --frozen --group sdk-tests pytest tests/v2/test_regression_properties.py
uv run --frozen --extra citations python benchmarks/citations_and_models.py
```

The first command uses an isolated Z3 dependency. Each query asks for a state
satisfying the premises and violating the conclusion. The script fails on a
satisfiable query, an unknown result, or a timeout. The queries cover the
mathematical models below. Hypothesis separately exercises the Python
implementation. Neither check verifies Python, Pydantic, jiter, or regex.

## Schema complexity

For fields, depth and estimated tokens the three contributions are capped at
30, 32 and 18. Recursion adds at most 20. A manually constructed
`SchemaAnalysis(total_fields=-1)` used to return a score of -2. The
implementation now clamps the sum to zero. Z3 checks the range and
monotonicity for arbitrary integer metrics and the transition to recursion.
`tests/coverage/test_schema_analyzer.py` checks the implementation and the
thresholds for warnings and errors. The score is a heuristic. It provides no
guarantee about the quality of a model's output.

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

## Work on long partial streams

For a single uninterrupted tool call, let `s` be the number of input
characters at a preview and `S` the sum of those lengths for previews
at or above 8,192 characters. At the first such preview, `S = s`.
The next scheduled preview waits until `t >= s + floor(s / 64)`.
Z3 verifies that `S <= 66s` implies `S + t <= 66t`.
A forced final preview adds at most the length of the input.

This bounds the total length of the large prefixes presented for parsing.
It says nothing about the runtime of user validators. The [stream tests](../tests/coverage/test_partial_snapshot_interval.py)
exercise the actual sync and async parsers, including empty chunks, deferred
text, truncation and the input limit.

## JSON extraction

In `_last_json_span`, a failed decode is charged the entire remaining suffix.
A successful decode is charged its consumed span. Starting with zero charged
and `16n` left, Z3 checks that every admitted step advances the cursor,
preserves the sum and never makes the balance negative. This bounds the
sum of charged character counts. It assumes the decoder returns an end
position within the input and after the opener. It says nothing about the
decoder's internal complexity or the cost of user validators.

A duplicate object key once hid a value nested beyond the 128-level limit.
An example is `{"x": <128 nested arrays>, "x": 0}`. Walking the decoded
dictionary sees only the zero. The depth check now takes all object pairs
from the decoder, treating containers as lists of children. The output is
still the original text, so the wire representation is unchanged.

Two bounds permit skipping that walk. Every complete JSON path of depth
`d` needs at least `2d` characters for its delimiters. Each of the `d−1`
ancestors has a distinct marker. An array contributes its opening bracket.
An object contributes the colon preceding the child container, with only
whitespace between. Markers in quoted strings can add false positives.
They cannot conceal a real marker. Starting at position −1 for zero
ancestors, Z3 checks the induction step giving a last marker at position
at least `d−2`. Given these grammar facts, Z3 checks that a string of
at most 256 characters or a string lacking markers from index 127 onward
cannot contain a complete path longer than 128 levels. Hypothesis checks
mixed arrays and objects, duplicate keys and quoted delimiters against
known nesting depths.

## Decision scores

For increasing finite bounds, Z3 checks the endpoints, order and bounds
of linear interpolation over the reals. Python floats can violate the
lower bound even with valid inputs. Bounds of `6.958328667684435` and
`6.958328667684436` with a ratio of `0.029592284495251062` produced
`6.958328667684434` on CPython. Increasing the ratio from
`0.3912960502346249` to its next representable value also decreased the
result for bounds of `5.405999249480544` and `9.230824398201769`.

When the bounds have the same sign, Instructor uses a fixed positive
difference, preserves the upper endpoint and caps the rounded value there.
When they straddle zero, both terms of the weighted sum increase with the
ratio and the difference need not be representable. Hypothesis checks both
endpoints and the next representable ratio for generated floats and these
counterexamples. The real arithmetic proof does not model machine rounding.

## Counterexamples on b01fff4e

| Proposed invariant | Counterexample | Behavior after the change |
| --- | --- | --- |
| An incomplete object cannot trigger root validation. | `{"":0,"x":1` marked the empty path complete. | Only a successful strict parse sets the root flag. |
| Streaming agrees with a complete `tasks` envelope regardless of field order. | When metadata preceded `tasks`, the parser treated the entire envelope as one record. An escaped key such as `t\u0061sks` had the same effect. | The scanner decodes the current outer key when an array starts. Property tests compare synchronous and asynchronous streams with Pydantic validation across chunk boundaries. |
| A completed snapshot is validated once. | A one-chunk object ran its validator again when the generator was exhausted. | The completed snapshot is validated before yielding. Exhaustion does no additional validation. |
| Building missing required children terminates. | For a model with required `child: "Cycle"`, the fragment `{` raised `RecursionError`. | A repeated missing ancestor ends the placeholder chain with `None`. |
| A repeated child type is converted once within a parent. | Two fields of the same model type produced distinct wrappers. | A parent-local dictionary shares the wrapper among siblings. |

Local sharing assumes a nested model's definition stays fixed during one
conversion. For a two-child hierarchy with the same child type on each side,
the number of wrapper constructions changes from `2^(d+1)-1` to `d+1`
at depth `d`. Separate top-level conversions remain independent.
The optional-model cache is bounded at 256 entries. Ordinary streams can
validate or construct from the original model directly.

## Remote media

For a positive integer limit and nonnegative chunk lengths, the accumulated
download size starts at zero and never exceeds the limit. Splitting a chunk
does not change whether its bytes fit. Z3 checks the inductive step and the
two-chunk equivalence over mathematical integers. The proof covers bytes
written to the output buffer. It does not bound HTTP, TLS, or decompressor
allocations.

`tests/v2/test_remote_fetch.py` compares the implementation with the total
body length, including understated headers and zero-length chunks. A NaN
limit previously disabled both comparisons. Limits must now be positive
integers before any connection opens. Another counterexample was
`fec0::1`, which Python can classify as global despite its site-local
scope. Both DNS checks and connected-peer validation reject the full
`fec0::/10` prefix.

## Extending a string between snapshots

For a plain model with required scalar fields, consider a repaired JSON prefix
inside a string. Decode the prefix plus `"}` with duplicate keys forbidden.
A successful decode must have ended at a string value of the outer object.
An unfinished key would need a colon and a value. A nested object or array
would need another closing delimiter. An incomplete escape cannot consume
the appended quote and still close the string. Unique keys and insertion
order therefore identify the active field as the last decoded key.

The shortcut only keeps objects whose decoded values are all immutable
scalars. Appending printable characters other than quote and backslash
extends the decoded value by exactly that text. Repeating this step preserves
the original prefix plus the suffix accumulated since the recorded offset.
When syntax reappears, the buffer receives those characters followed by
the repaired raw fragment. If the scanner is still inside a string, wrap
the fragment in quotes and require a complete decode. This proves it
contains no intervening field boundary. Add any pending backslash to the
front. An unmatched final backslash is deferred only when the installed
decoder preserves the field in that case. Otherwise, or if a Unicode
escape is incomplete, decode the entire buffered prefix.

The distinction matters. For `{"text":"ab` followed by a backslash,
jiter 0.6.1 omits the field, while 0.18 returns the value `ab`. The installed
decoder itself decides whether a one-character continuation has resolved
the pending escape. Longer uncertain suffixes fall back to a fresh decode.
The raw buffer therefore includes every repaired escape exactly once.

Every snapshot gets its own model and field set. A new tool call clears the
saved prefix. A completed document always takes the original validation path.

`tests/coverage/test_partial_completeness.py` compares every snapshot with a
fresh decode, including duplicate keys, nested metadata, Unicode escapes and
mutation by the consumer. This argument assumes the JSON decoder preserves
insertion order and implements its documented duplicate-key check.

## Validation context in cache keys

A validator can distinguish a list from a tuple even though JSON encodes
both as an array. For requests with validation context, the version 3 key
tags each sequence with its Python type. Every other accepted value retains
its JSON kind. Only dictionaries with string keys are admitted. A list
shaped like a type tag acquires its own list tag, so it cannot impersonate
a tuple. Applying the same argument to every child gives a unique
representation up to dictionary order, before hashing. Non-finite numbers,
opaque policy objects, cycles and invalid Unicode bypass caching.

Plain record requests retain version 2 without context. Adapters use version
4 so an older, unwrapped result cannot silently become an envelope. The
partition assumes that validators depend on values and ignore object identity
and mapping order.

ASCII JSON encodes an emoji and the corresponding pair of literal surrogate
characters identically. Z3 checks the range and inverse of the UTF-16
conversion for every supplementary Unicode scalar. Both escapes start with
`\ud`. When this prefix occurs, strict UTF-8 encoding of the original text
rejects the literal surrogates. Valid requests retain the same hashes.
`tests/v2/test_cache_identity_contracts.py` reproduces the collision before
hashing. It also checks that masked credentials bypass caching and mutable
HTTP headers partition entries. This does not prove that the hashing algorithm
is collision-free.

## Generated model lifetime

A prepared response model holds its source class and source validator. The
cache owns only a weak reference to the prepared class. As long as the class
lives, Python cannot reuse the source or validator ID for another object.
A forced Pydantic rebuild replaces the validator and therefore selects a
new entry. Repeated calls can return the same live prepared class. Treat its
class attributes as shared. The allocation tests exercise garbage collection,
source rebuilds and eviction from the public schema cache.

## Local schema references

The analyzer recognizes a cycle by revisiting an active schema node. The
same node can be reached by a property, `#`, an escaped pointer or a
percent-encoded pointer. A second visit to a completed node reuses its
height without counting its fields twice. For a finite acyclic graph,
induction on height gives the same maximum nesting depth as expanding every
reference. For a cyclic graph the reported depth is a traversal estimate,
and `has_recursion` is set. Unresolved pointers are ignored for advisory
analysis. Tool-schema expansion rejects invalid targets.

## Validation retry budgets

A validation retry is eligible only when all attempts have compatible
usage and the cumulative charge is strictly below the positive budget.
A successful extraction can cross the budget. The budget cannot limit
the size of the response already in flight.

Start with zero charges and zero observed tokens. For each attempt, add
the reported total, or the sum of disjoint counters when all required
counts are available. An absent optional cache count contributes zero.
Reject malformed, negative or contradictory counts. In the model,
`components` is the sum of known disjoint counts. A trusted reported
total is at least `components`. Z3 checks that cumulative charges stay
monotone, cover the observed counts, and cannot authorize a retry at or
above the budget. The model assumes accurate provider counters.

A previous implementation accepted 12 input tokens and 4 output tokens
with a reported total of 0. That could allow another attempt with a
budget of 10. The generated Chat and Responses tests vary the limit and
inconsistent totals. A second counterexample is a response hook that
replaces a one-token charge with zero. With a one-token budget and an
invalid result, the old check would send another request. Instructor now
requires a verified charge before and after the hook. Z3 checks that a
hook cannot authorize a retry at the limit if the two charges must
agree. This assumes the original provider charge was accurate. See
`tests/v2/test_retry_budget.py`.

## Limits

- Flattened field paths still collide. A literal key `a.b` and nested key
  `b` under `a` have the same path. The empty field can still appear as
  `""` in the legacy path set. Use `document_complete` or
  `is_path_complete(())` to query the root. A tuple such as `("a.b",)`
  or `("a", "b")` preserves key boundaries. An integer indexes an array.
- A separate chunk of trailing whitespace can yield another complete
  snapshot. The validation guarantee applies per snapshot.
- The citation filter can still fall back to an expensive fuzzy search.
- Hypothesis docstrings identify individual behaviors associated with commits.
  A link establishes neither exhaustive coverage of a multi-fix commit nor
  a proof. Live provider behavior and external API latency remain untested.

## Streamed tool identity

A counterexample to taking the first function is a receipt whose old and
corrected versions have the same schema. The old version can come from an
unrelated tool. Field validation alone accepts either record.

Model each streamed slot as unseen, selected or ignored. A first named
fragment selects the slot only if the name matches. Later fragments often
omit the name. The decoder remembers the earlier decision and raises if a
later name contradicts it. A single-result request also rejects a second
selected slot.

Starting from zero selected slots, Z3 checks two inductive steps for
successful transitions. A known slot keeps its selection and a named
fragment agrees with that selection. In single-result mode, the count
stays at most one and the flag recording a match agrees with the count.
These checks assume stable provider slot IDs. They cannot identify an
unnamed first fragment. Compatibility with older recordings requires
accepting that fragment. Tests in `tests/v2/test_tool_selection.py`
exercise the Python implementation, including conflicting names and
malformed replies.
