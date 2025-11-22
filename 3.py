import math
import random
import itertools
import multiprocessing
from sympy import primerange
import time

c = 3.38


def gcd(a, b):
    while b != 0:
        a, b = b, a % b  # ok
    return a


def jacobi_symbol(a, b):
    if b <= 0 or b % 2 == 0:
        raise ValueError("b має бути додатним непарним цілим числом")  # ok
    a = a % b
    result = 1

    while a != 0:
        while a % 2 == 0:
            a //= 2
            if b % 8 in (3, 5):
                result = -result

        a, b = b, a
        if a % 4 == 3 and b % 4 == 3:
            result = -result

        a %= b

    if b == 1:
        return result
    else:
        return 0


def solovay_strassen(p, k=40):
    if p < 2:
        raise ValueError("p має бути натуральним числом більше 1")  # ok
    if p == 2:
        return True
    if p % 2 == 0:
        return False

    i = 0

    while i < k:

        x = random.randint(2, p - 1)
        g = gcd(x, p)
        if g > 1:
            return False
        j_s = jacobi_symbol(x, p)
        d = pow(x, (p - 1) // 2, p)
        if j_s == -1:
            j_s = p - 1
        if d != j_s:
            return False

        i += 1

    return True


def factor_base(n):
    log_n = math.log(n)

    if log_n > 0:
        log_log_n = math.log(log_n)
    else:
        log_log_n = 1.0

    numerator = math.sqrt(log_n * log_log_n)
    denominator = math.sqrt(2.0)
    exponent = numerator / denominator

    B_real = c * math.exp(exponent)
    B = int(max(2, B_real))

    return list(primerange(2, B))


def is_alpha_k_smooth(alpha_k, base_S):
    exps = [0] * len(base_S)
    x = int(alpha_k)
    for i, p in enumerate(base_S):
        while x % p == 0:
            x //= p
            exps[i] += 1
        if x == 1:
            return exps
    return None


def inv(a, m):
    a %= m
    if math.gcd(a, m) != 1:
        return None
    return pow(a, -1, m)


def solve_linear_system_mod(A, b, mod):

    m = len(A)
    n = len(A[0])
    M = [A[i][:] + [b[i] % mod] for i in range(m)]

    row = 0
    for col in range(n):
        el = None
        for r in range(row, m):
            if M[r][col] % mod != 0:
                el = r
                break
        if el is None:
            continue

        M[row], M[el] = M[el], M[row]
        inv_piv = inv(M[row][col], mod)
        if inv_piv is None:
            continue

        for j in range(col, n + 1):
            M[row][j] = (M[row][j] * inv_piv) % mod

        for r in range(m):
            if r != row and M[r][col] % mod != 0:
                factor = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] = (M[r][j] - factor * M[row][j]) % mod

        row += 1
        if row == m:
            break

    x = [0] * n
    for i in range(n):
        x[i] = M[i][n] % mod
    return x


def collect_relations_sequential(p, alpha, base_S, n, num_relations):
    relations = []
    while len(relations) < num_relations:
        k = random.randrange(0, n)
        alpha_k = pow(alpha, k, p)
        exps = is_alpha_k_smooth(alpha_k, base_S)
        if exps is not None:
            relations.append((k, exps))
    return relations


def find_one_relation(args):
    p, alpha, base_S, n, arg_gen = args
    gen = random.Random(arg_gen)
    while True:
        k = gen.randrange(0, n)
        alpha_k = pow(alpha, k, p)
        exps = is_alpha_k_smooth(alpha_k, base_S)
        if exps is not None:
            return k, exps


def collect_relations_parallel(p, alpha, base_S, n, num_relations, num_processes=None):
    if num_processes is None:
        num_processes = max(1, multiprocessing.cpu_count() - 1)

    relations = []
    with multiprocessing.Pool(processes=num_processes) as pool:
        args_iter = (
            (p, alpha, base_S, n, random.randrange(1 << 30))
            for _ in itertools.count()
        )

        for k, exps in pool.imap_unordered(find_one_relation, args_iter):
            relations.append((k, exps))
            if len(relations) >= num_relations:
                pool.terminate()
                break

    return relations


def index_calculus_Zp(
        p,
        alpha,
        beta,
        extra_relations=15,
        parallel=False,
        num_processes=None
):

    if solovay_strassen(p) == False:
        raise ValueError("p має бути простим числом.")

    if not (1 < alpha < p and 1 < beta < p):
        raise ValueError("alpha та beta повинні бути в діапазоні (1, p).")

    n = p - 1

    base_S = factor_base(n)
    t = len(base_S)
    num_relations = t + extra_relations

    if parallel:
        relations = collect_relations_parallel(
            p, alpha, base_S, n, num_relations, num_processes)
    else:
        relations = collect_relations_sequential(
            p, alpha, base_S, n, num_relations)

    A = [exp for (_, exp) in relations]
    b = [k % n for (k, _) in relations]

    logs = solve_linear_system_mod(A, b, n)

    while True:
        l = random.randrange(0, n)
        val = (beta * pow(alpha, l, p)) % p
        exps = is_alpha_k_smooth(val, base_S)

        if exps is None:
            continue

        sum = 0
        for d_i, log_alpha_p_i in zip(exps, logs):
            sum = (sum + d_i * log_alpha_p_i) % n

        x = (sum - l) % n

        if pow(alpha, x, p) == beta % p:
            return x, base_S, logs


if __name__ == "__main__":
    p = 37338841
    alpha = 16301289
    beta = 14256935

    t0 = time.perf_counter()
    x1, base, logs = index_calculus_Zp(
        p,
        alpha,
        beta,
        parallel=True
    )
    t1 = time.perf_counter()
    time1 = t1 - t0

    print(f"\nЗнайдений x з розпаралелюванняm: {x1}")
    print(f"Перевірка: {pow(alpha, x1, p)} = {beta}")
    print(f"Час роботи алгоритму з розпаралелюванняm: {time1:.3f} сек")

    t2 = time.perf_counter()
    x2, base1, logs1 = index_calculus_Zp(
        p=p,
        alpha=alpha,
        beta=beta,
        parallel=False
    )
    t3 = time.perf_counter()
    time2 = t3 - t2

    print(f"\nЗнайдений x без розпаралелювання: {x2}")
    print(f"Перевірка: {pow(alpha, x2, p)} = {beta}")
    print(f"Час роботи алгоритму без розпаралелювання: {time2:.3f} сек")
