"""0/1 knapsack solver for make.fun's "0/1 Knapsack Blitz" bounty.

Reads the batch from /input/<id>.in (the only file in /input) and writes
one answer per case to /output/<id>.out.  Standard input is closed and
standard output is not read, so files are used, not stdio.

Per case the solver picks the cheapest exact method under the bound the
case meets (RULES.txt):
  (1) n*W <= 2,000,000  -> DP over capacities
  (2) n*total_value <= 2,000,000 -> DP over values
  (3) n <= 30 -> meet-in-the-middle
  (4) total usable weight <= W -> sum of all values

Only safe reductions are applied: items heavier than W can never be
taken, and items of value 0 never change the answer.  Note that
"dominated" items are NOT removed: an item that is lighter and at
least as valuable as another can still be needed together with it
(e.g. two (5, 10) items with W = 10 have optimum 20, not 10), so
removing dominated items would be wrong.
"""

import os


def dp_capacity(items, W):
    """items: list of (weight, value).  Returns max value with
    weight <= W.  dp[w:] = max(dp[w:], dp[:-w] + v) per item, in
    list-comprehension form (the shifted slice is a copy, so the
    0/1 descending semantics hold)."""
    dp = [0] * (W + 1)
    for w, v in items:
        shifted = dp[:W + 1 - w]
        dp[w:] = [a if a >= b else b
                  for a, b in zip(dp[w:], map(v.__add__, shifted))]
    return dp[W]


def dp_value(items, W, total_value):
    """dp[x] = min weight achieving value x.  Returns max value with
    weight <= W."""
    INF = 1 << 62
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        shifted = dp[:total_value + 1 - v]
        dp[v:] = [a if a <= b else b
                  for a, b in zip(dp[v:], map(w.__add__, shifted))]
    for val in range(total_value, -1, -1):
        if dp[val] <= W:
            return val
    return 0


def meet_in_middle(items, W):
    """items: list of (weight, value), len <= 30."""
    half = len(items) // 2
    left, right = items[:half], items[half:]

    def gen(part):
        sums = [(0, 0)]
        for w, v in part:
            sums += [(sw + w, sv + v) for sw, sv in sums if sw + w <= W]
        # Pareto prune the subset list: sort by weight, keep strictly
        # increasing values (this prunes subsets, not items, so it is
        # exact).
        sums.sort()
        pruned = []
        best = -1
        for sw, sv in sums:
            if sv > best:
                pruned.append((sw, sv))
                best = sv
        return pruned

    la = gen(left)
    lb = gen(right)
    rb_weights = [w for w, _ in lb]
    # lb values are strictly increasing with weight, so bisect on
    # weights and take the value at the found index.
    import bisect
    ans = 0
    for w, v in la:
        i = bisect.bisect_right(rb_weights, W - w) - 1
        if i >= 0:
            tot = v + lb[i][1]
            if tot > ans:
                ans = tot
    return ans


def sparse_pareto(items, W):
    """Fallback: maintain the Pareto frontier of (weight, value) pairs
    over subsets.  Exact, used only if a case met none of the four
    bounds (the rules say every case meets one)."""
    pairs = [(0, 0)]
    for w, v in items:
        new = [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
        merged = sorted(pairs + new)
        pruned = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                pruned.append((pw, pv))
                best = pv
        pairs = pruned
    return pairs[-1][1] if pairs else 0


def solve_case(raw_items, W):
    # Usable items only; value-0 items never change the answer.
    usable = [(w, v) for w, v in raw_items if w <= W and v > 0]
    if not usable or W == 0:
        return 0
    total_weight = 0
    total_value = 0
    for w, v in usable:
        total_weight += w
        total_value += v
    if total_weight <= W:
        return total_value
    n = len(usable)
    cost_cap = n * W
    cost_val = n * total_value
    if cost_cap <= 2_000_000 and cost_cap <= cost_val:
        return dp_capacity(usable, W)
    if cost_val <= 2_000_000:
        return dp_value(usable, W, total_value)
    if n <= 30:
        return meet_in_middle(usable, W)
    if cost_cap <= 2_000_000:
        return dp_capacity(usable, W)
    if W <= 5_000_000:
        return dp_capacity(usable, W)
    return sparse_pareto(usable, W)


def main():
    # In the server's Docker sandbox /input and /output are mounts.
    # Under grade-local --driver process they are stand-in directories
    # named by MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, so honour those
    # when set and fall back to the mounts otherwise.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    names.sort()
    in_name = names[0]
    case_id = in_name[:-3]
    with open(os.path.join(in_dir, in_name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos] if nums else 0
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((nums[pos], nums[pos + 1]))
            pos += 2
        out_lines.append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w") as fh:
        fh.write("\n".join(out_lines))
        if out_lines:
            fh.write("\n")


if __name__ == "__main__":
    main()
