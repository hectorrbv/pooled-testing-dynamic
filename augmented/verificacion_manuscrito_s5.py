"""Second-way checks of Francisco's manuscript (10-Nov-2026 PDF), sections 5.2, 5.4 and C.1-C.4.
IA support code, not validated by Hector: diagnostic status only.
(1) Drift of the fair-prior potential when refining an atom: formula (31) vs direct enumeration.
(2) Lemmas 5.4, 5.5, 5.6 on random deterministic adaptive (crossing) policies, exact arithmetic on probabilities.
"""
from fractions import Fraction as F
from math import comb, log2
import itertools, random

def psi(m, r):
    return F((m - 2 * r) ** 2, m)

def drift_formula(m, r, k):
    first = F(4 * r * (m - r), m * (m - 1))
    a = F(k * comb(r, k), comb(m, k))
    b = F((m - k) * comb(r, m - k), comb(m, m - k))
    return first - a - b

def child_value(size, cnt):
    # count 0: cleared welfare = size; all infected: discarded (0); interior: potential
    if cnt == 0:
        return F(size)
    if cnt == size:
        return F(0)
    return psi(size, cnt)

def drift_direct(m, r, k):
    tot = F(0)
    for s in range(max(0, k - (m - r)), min(k, r) + 1):
        p = F(comb(r, s) * comb(m - r, k - s), comb(m, k))
        tot += p * (child_value(k, s) + child_value(m - k, r - s))
    return tot - psi(m, r)

bad = 0
table = {}
for m in range(2, 41):
    best = None
    for r in range(1, m):
        for k in range(1, m):
            d1, d2 = drift_formula(m, r, k), drift_direct(m, r, k)
            if d1 != d2:
                bad += 1
            if best is None or d2 > best[0]:
                best = (d2, r, k)
    table[m] = best
print("(1) refine drift: formula (31) vs direct enumeration, m=2..40, mismatches:", bad)
print("    max drift by m (value, r, k):")
for m in range(2, 13):
    print("     m=%2d  %s = %.4f  at r=%d k=%d" % (m, table[m][0], float(table[m][0]), table[m][1], table[m][2]))
gmax = max(table.items(), key=lambda kv: kv[1][0])
print("    overall max m<=40: m=%d value %s = %.4f ; 9/8 = 1.125" % (gmax[0], gmax[1][0], float(gmax[1][0])))
# virgin opening: E[min(psi, actual)] with all-infected discarded
for m in (1, 2, 3, 5, 8):
    e = sum(F(comb(m, r), 2 ** m) * child_value(m, r) for r in range(m + 1))
    print("    virgin root m=%d: exact drift %s (formal bound 1)" % (m, e))

def run_policy(n, B, G, q, seed):
    """Random deterministic adaptive policy with crossing pools: next pool is a seeded function of the history."""
    worlds = list(itertools.product((0, 1), repeat=n))  # 1 = infected
    def prob(z):
        p = F(1)
        for i, zi in enumerate(z):
            p *= (1 - q[i]) if zi else q[i]
        return p
    cache = {}
    def pool(hist):
        if hist not in cache:
            rnd = random.Random(hash((seed, hist)))
            if rnd.random() < 0.08:
                cache[hist] = ()
            else:
                size = rnd.randint(1, min(G, n))
                cache[hist] = tuple(sorted(rnd.sample(range(n), size)))
        return cache[hist]
    by_hist, sig, exposed = {}, {}, {}
    for z in worlds:
        hist, counts, touched = (), [], set()
        s = [[0] * B for _ in range(n)]
        stopped = False
        for t in range(B):
            T = () if stopped else pool(hist)
            if not T:
                stopped = True
                counts.append(0)
                hist = hist + ((T, 0),)
                continue
            c = sum(z[i] for i in T)
            for i in T:
                s[i][t] = 1
                touched.add(i)
            counts.append(c)
            hist = hist + ((T, c),)
        by_hist.setdefault(tuple(counts), []).append(z)
        sig[z] = s
        exposed[z] = touched
    c = [F(0)] * n
    expo = [F(0)] * n
    for h, zs in by_hist.items():
        for i in range(n):
            if all(z[i] == 0 for z in zs):
                # certified healthy on this transcript (also true if never touched only when impossible)
                c[i] += sum(prob(z) for z in zs)
    for z in worlds:
        for i in exposed[z]:
            expo[i] += prob(z)
    return c, expo, len(by_hist)

random.seed(20261113)
viol = {"5.4": 0, "5.5": 0, "5.6": 0, "y<=exposure": 0, "K": 0}
tight55 = 0.0
N = 0
for trial in range(4000):
    n = random.randint(2, 6)
    B = random.randint(1, 4)
    G = random.randint(1, min(4, n))
    q = [F(random.choice([1, 2, 3, 5, 10, 25, 50, 60, 75, 90, 97]), 100) for _ in range(n)]
    c, expo, K = run_policy(n, B, G, q, trial)
    y = [c[i] / q[i] for i in range(n)]
    N += 1
    if any(y[i] > expo[i] for i in range(n)):
        viol["y<=exposure"] += 1
    if sum(y) > B * G:
        viol["5.4"] += 1
    lhs = sum(float(c[i]) * log2(1 / float(q[i])) for i in range(n))
    rhs = B * log2(G + 1)
    tight55 = max(tight55, lhs / rhs)
    if lhs > rhs + 1e-12:
        viol["5.5"] += 1
    if sum(y[i] for i in range(n) if q[i] <= F(1, 2)) > 2 * (2 ** B - 1):
        viol["5.6"] += 1
    if K > (G + 1) ** B:
        viol["K"] += 1
print("(2) random adaptive crossing policies:", N, "instances (n<=6, B<=4, G<=4, heterogeneous q)")
print("    violations:", viol)
print("    largest LHS/RHS seen in Lemma 5.5: %.4f" % tight55)
