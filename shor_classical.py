import math
from fractions import Fraction


def powers_of_a(a, N, m):
    c, out = a % N, []
    for _ in range(m):
        out.append(c)
        c = (c * c) % N
    return out


def cf_expansion(num, den):
    a = []
    while den:
        q = num // den
        a.append(q)
        num, den = den, num - q * den
    return a


def convergents(cf):
    h_prev, h, k_prev, k = 0, 1, 1, 0
    out = []
    for ai in cf:
        h_prev, h = h, ai * h + h_prev
        k_prev, k = k, ai * k + k_prev
        out.append((h, k))
    return out


def order_candidates_from_x(x, m, N, a):
    M = 2 ** m
    t_max = max(2, math.ceil(math.log2(N)))
    log = []
    if x == 0:
        log.append("x = 0: no information about the order; try the next measurement")
        return None, None, log
    cf = cf_expansion(x, M)
    log.append(f"x = {x}:  phi = {x}/{M} = {Fraction(x, M)} = {x / M:.6f}")
    log.append(f"  continued fraction: [{cf[0]}; {', '.join(map(str, cf[1:]))}]")
    last_k = None
    for h, k in convergents(cf):
        if h == 0:
            continue
        if k >= N:
            log.append(f"  {h}/{k}: denominator >= N = {N}, stop")
            break
        last_k = k
        if pow(a, k, N) == 1:
            log.append(f"  {h}/{k}: a^{k} mod N = 1  ->  r = {k}")
            return k, k, log
        log.append(f"  {h}/{k}: a^{k} mod N = {pow(a, k, N)} != 1")
    if last_k:
        hit = next((t * last_k for t in range(2, t_max + 1) if pow(a, t * last_k, N) == 1), None)
        if hit:
            log.append(f"  gcd(s,r) > 1: multiple {hit // last_k}*{last_k} = {hit}, a^{hit} mod N = 1  ->  r = {hit}")
            return hit, last_k, log
    return None, last_k, log


def recover_order(counts, m, N, a, max_tries=10):
    logs, L = [], 1
    for x, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:max_tries]:
        r, k, log = order_candidates_from_x(x, m, N, a)
        logs.extend(log)
        if r is not None:
            return r, logs
        if k:
            L = math.lcm(L, k)
            if L < N and pow(a, L, N) == 1:
                logs.append(f"  LCM of denominators = {L}: a^{L} mod N = 1  ->  r = {L}")
                return L, logs
    return None, logs


def analyse_order(N, a, r):
    if r is None:
        return "Order not recovered; repeat the measurement."
    if r % 2 == 1:
        return f"FAILURE: r = {r} is odd, r/2 is not an integer"
    y = pow(a, r // 2, N)
    if y == 1:
        return f"FAILURE: a^(r/2) mod N = 1; no nontrivial factor"
    if y == N - 1:
        return (f"FAILURE: the trivial root a^(r/2) = {a}^{r // 2} = {y} ≡ -1 (mod {N}); "
                f"gcd(a^(r/2)+1, N) = N")
    p, q = math.gcd(y - 1, N), math.gcd(y + 1, N)
    if not 1 < p < N:
        return "FAILURE: no nontrivial factor"
    return (f"SUCCESS: a^(r/2) mod N = {y};  gcd({y}-1, {N}) = {p},  gcd({y}+1, {N}) = {q}"
            f"  ->  {N} = {p} x {N // p}")
