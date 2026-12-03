# /// script
# requires-python = ">=3.10"
# dependencies = ["z3-solver==5.4.1.0"]
# ///
"""Check inductive lemmas with Z3. See benchmarks/invariants.md for scope."""

from z3 import And, Bools, If, Implies, Ints, Not, Or, Solver, Xor, unsat


def prove(name, premises, conclusion):
    solver = Solver()
    solver.set(timeout=10_000)
    solver.add(*premises, Not(conclusion))
    result = solver.check()
    if result != unsat:
        raise AssertionError(f"{name}: {result}\n{solver.sexpr()}")
    print(f"{name}: {result}")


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


if __name__ == "__main__":
    citations()
    sanitizer()
    extraction()
