# Founder and mathematical originator: Adrien D. Thomas
# ProCityHub / GARVIS / Genesis X — Native AI
# Indigenous-led, Treaty 6, Pelican Lake First Nation
# 2026-12-22 | SOFTWARE_TEST | Run 006 historical regression
# Q_k²(j)=j mod k, equal to j on canonical residues.
# Q2 is idempotent on integers and identity on Z/2.
# Pair traceability differs from single-value reconstruction.
import itertools as it
import math as m
import unittest

phi = (1 + m.sqrt(5)) / 2
alpha = 1 / phi
beta = 1 / phi**2


def C(o, a, b):
    return o * a**alpha * b**beta


def close(x, y):
    return m.isclose(x, y, rel_tol=1e-15)


class Regression(unittest.TestCase):
    def check(self, label, value):
        with self.subTest(label=label):
            print("PASS" if value else "FAIL", label, flush=True)
            self.assertTrue(value, label)

    def test_predictions(self):
        check = self.check
        for a, b in it.product(range(2, 13), repeat=2):

            def f(i, a=a, b=b):
                return -(-i % b) % a

            S = set(map(f, range(48)))
            check(f"image {a, b}", len(S) == min(a, b) and S <= set(range(a)))
            if b % a == 0:
                check(f"reduction {a, b}", all(f(i) == i % a for i in range(48)))
            if a % b == 0 and b < a:
                check(f"projection {a, b}", all(f(i) == i for i in S))
        for n in (96, 99):
            D = range(n)
            R = [tuple((i - j) % n for j in D) for i in D]
            T = [tuple((i + j) % n for j in D) for i in D]
            Q = tuple(-i % n for i in D)
            M = tuple(reversed(D))

            def mul(a, b):
                return tuple(a[i] for i in b)

            check("involution", len(set(R)) == n and all(mul(r, r) == T[0] for r in R))
            for name, L, H, W, s in [
                ("RR", R, R, T, -1),
                ("RT", R, T, R, -1),
                ("TR", T, R, R, 1),
                ("TT", T, T, T, 1),
            ]:
                check(
                    name + str(n),
                    all(mul(L[i], H[j]) == W[(i + s * j) % n] for i, j in it.product(D, repeat=2)),
                )
            check(
                "direction", Q == R[0] and M == R[-1] and mul(Q, M) == T[1] and mul(M, Q) == T[-1]
            )
            check("triple", mul(mul(Q, M), Q) == R[1] == mul(T[1], Q) != mul(T[2], Q))
            seen = {T[0]}
            todo = list(seen)
            while todo:
                z = todo.pop()
                for g in (Q, M):
                    y = mul(g, z)
                    if y not in seen:
                        seen.add(y)
                        todo.append(y)
            check("closure", seen == set(R + T) and len(seen) == 2 * n)
            z = T[0]
            for _order in range(1, n + 1):
                z = mul(z, mul(Q, M))
                if z == T[0]:
                    break
            check("order", z == T[0] and _order == n)


if __name__ == "__main__":
    unittest.main()
