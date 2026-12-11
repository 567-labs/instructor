# /// script
# requires-python = ">=3.10"
# dependencies = ["z3-solver==5.4.1.0"]
# [tool.ty.analysis]
# allowed-unresolved-imports = ["z3"]
# ///
"""Check inductive lemmas with Z3. See benchmarks/invariants.md for scope."""

from z3 import And, Bools, If, Implies, Ints, Not, Or, Reals, Solver, Xor, unsat


def prove(name, premises, conclusion):
    solver = Solver()
    solver.set(timeout=10_000)
    solver.add(*premises, Not(conclusion))
    result = solver.check()
    if result != unsat:
        raise AssertionError(f"{name}: {result}\n{solver.sexpr()}")
    print(f"{name}: {result}")


def partial_previews():
    size, next_size, total = Ints("last_preview next_preview sum_of_large_prefixes")
    prove(
        "the sum of large preview lengths grows at most linearly",
        [size >= 8192, next_size >= size + size / 64, total <= 66 * size],
        total + next_size <= 66 * next_size,
    )


def citations():
    n, k, w, r = Ints("length budget width remainder")
    prove(
        "blocks fit and are nonempty",
        [k >= 1, 3 * k <= n, n == w * (k + 1) + r, 0 <= r, r < k + 1],
        And(w >= 1, w * (k + 1) <= n),
    )
    a, b, c, d, p = Ints("start1 end1 start2 end2 edit_position")
    (insert,) = Bools("insertion")

    def disrupts(start, end):
        # An insertion at a block boundary does not split either block.
        return And(If(insert, start < p, start <= p), p < end)

    prove(
        "one edit cannot disrupt two blocks",
        [a < b, b <= c, c < d],
        Not(And(disrupts(a, b), disrupts(c, d))),
    )
    m, alive, killed = Ints("edits intact disrupted_by_next_edit")
    prove(
        "intact-block lower bound is inductive",
        [0 <= m, m < k, alive >= k + 1 - m, 0 <= killed, killed <= 1],
        And(alive - killed >= k + 1 - (m + 1), alive - killed >= 1),
    )
    deletes, inserts, substitutes = Ints("deletes inserts substitutes")
    prove(
        "matched span cannot be too short",
        [
            deletes >= 0,
            inserts >= 0,
            substitutes >= 0,
            deletes + inserts + substitutes <= k,
        ],
        n - deletes + inserts >= n - k,
    )


def sanitizer():
    inside, escaped, initial, quote = Bools("inside escaped initial_inside quote")
    (count,) = Ints("unescaped_quotes")
    # ASCII without C0, DEL, or backslash. No character creates a new escape.
    # The reference transition consumes an incoming escape without toggling.
    after = If(inside, Or(escaped, Not(quote)), quote)
    count_after = count + If(And(quote, Not(escaped)), 1, 0)
    prove(
        "ASCII quote parity agrees with lexical transition",
        [count >= 0, Implies(escaped, inside), inside == Xor(initial, count % 2 == 1)],
        after == Xor(initial, count_after % 2 == 1),
    )


def extraction():
    n, pos, start, end, left, charged = Ints("size position start end left charged")
    (fail,) = Bools("failed_decode")
    cost = If(fail, n - start, end - start)
    next_pos = If(fail, start + 1, end)
    prove(
        "JSON scan progresses within the decode budget",
        [
            0 <= pos,
            pos <= start,
            start < n,
            Implies(Not(fail), And(start < end, end <= n)),
            charged >= 0,
            charged + left == 16 * n,
            left >= n - start,
        ],
        And(
            pos < next_pos,
            next_pos <= n,
            left - cost >= 0,
            charged + cost <= 16 * n,
            charged + cost + (left - cost) == 16 * n,
        ),
    )

    k, p, q = Ints("markers latest_marker next_marker")
    prove(
        "Sorted ancestor positions advance by at least one",
        [k >= 0, p >= k - 1, p < q],
        q >= k,
    )
    depth, limit = Ints("depth depth_limit")
    prove(
        "A short span or absence of a late ancestor rules out excess nesting",
        [depth >= 1, n >= 2 * depth, p >= depth - 2, Or(n <= 2 * limit, p < limit - 1)],
        depth <= limit,
    )


def decisions():
    lo, hi, t, u = Reals("lo hi t u")
    x = lo * (1 - t) + hi * t
    y = lo * (1 - u) + hi * u
    prove(
        "exact score interpolation is bounded and monotone",
        [lo < hi, 0 <= t, t <= u, u <= 1],
        And(
            lo <= x, x <= y, y <= hi, Implies(t == 0, x == lo), Implies(u == 1, y == hi)
        ),
    )


def complexity():
    def score(fields, depth, tokens, recursive):
        def cap(value, maximum):
            return If(value < maximum, value, maximum)

        raw = (
            cap(fields * 2, 30)
            + cap(depth * 8, 32)
            + cap(tokens / 100, 18)
            + If(recursive, 20, 0)
        )
        return If(raw < 0, 0, raw)

    f, g, d, e, t, u = Ints("fields more_fields depth more_depth tokens more_tokens")
    r, s = Bools("recursive still_recursive")
    x, y = score(f, d, t, r), score(g, e, u, s)
    prove(
        "schema complexity is bounded and monotonic",
        [f <= g, d <= e, t <= u, Implies(r, s)],
        And(0 <= x, x <= y, y <= 100),
    )


def download():
    limit, size, a, b = Ints("limit size first_chunk second_chunk")
    initial = [limit > 0, 0 <= size, size <= limit, a >= 0, b >= 0]
    updated = If(size + a > limit, size, size + a)
    prove(
        "each write preserves the byte cap",
        initial,
        And(size <= updated, updated <= limit),
    )
    prove(
        "chunk boundaries do not change acceptance",
        initial,
        (size + a + b <= limit) == And(size + a <= limit, updated + b <= limit),
    )


def retry_budget():
    budget, billed, observed, reported, components = Ints(
        "budget previous_charge previous_components reported components"
    )
    total, known, prior = Bools("has_total complete_components complete_history")
    charge = If(total, reported, components)
    trusted = And(prior, components >= 0, If(total, reported >= components, known))
    authorized = And(trusted, billed + charge < budget)
    premises = [budget > 0, billed >= observed, observed >= 0]
    prove(
        "trusted charges cover every prefix of known disjoint counts",
        [*premises, trusted],
        And(billed + charge >= billed, billed + charge >= observed + components),
    )
    (original,) = Ints("original_provider_charge")
    prove(
        "an observer cannot authorize another retry after the provider's charge reaches the limit",
        [*premises, original >= 0, billed + original >= budget],
        Not(And(authorized, charge == original)),
    )
    prove(
        "a budgeted retry requires known usage below the limit",
        [*premises, authorized],
        And(prior, Or(total, known), observed + components < budget),
    )


def unicode_cache_keys():
    """ASCII JSON writes supplementary code points as two UTF-16 escapes."""
    (point,) = Ints("unicode_scalar")
    offset = point - 0x10000
    high, low = 0xD800 + offset / 1024, 0xDC00 + offset % 1024
    prove(
        "surrogate collisions require a d-prefixed escape and identify a unique scalar",
        [0x10000 <= point, point <= 0x10FFFF],
        And(
            high / 4096 == 13,
            low / 4096 == 13,
            0xD800 <= high,
            high <= 0xDBFF,
            0xDC00 <= low,
            low <= 0xDFFF,
            (high - 0xD800) * 1024 + low - 0xDC00 == offset,
        ),
    )


def tool_slots():
    """One transition of ToolSlots.accept, starting from a consistent slot count."""
    known, selected, named, match, single, found = Bools(
        "known selected named match single found"
    )
    (count,) = Ints("selected_count")
    wanted = Or(Not(named), match)
    accepted = If(known, selected, wanted)
    changed = And(known, named, selected != wanted)
    duplicate = And(Not(known), wanted, found, single)
    valid = [Not(changed), Not(duplicate)]
    prove(
        "foreign tool names and later unlabeled deltas cannot cross slots",
        valid,
        And(Implies(named, accepted == match), Implies(known, accepted == selected)),
    )
    next_count = count + If(And(Not(known), accepted), 1, 0)
    prove(
        "a successful single-result stream selects at most one slot",
        [
            *valid,
            single,
            count >= 0,
            count <= 1,
            found == (count > 0),
            Implies(And(known, selected), found),
        ],
        And(next_count <= 1, Or(found, accepted) == (next_count > 0)),
    )


if __name__ == "__main__":
    complexity()
    citations()
    sanitizer()
    partial_previews()
    extraction()
    decisions()
    download()
    retry_budget()
    unicode_cache_keys()
    tool_slots()
