# Founder and mathematical originator: Adrien D. Thomas
# ProCityHub / GARVIS / Genesis X — Native AI
# Indigenous-led, Treaty 6, Pelican Lake First Nation
# 2026-12-22 | SOFTWARE_TEST | Run 006 historical regression
# Q_k²(j)=j mod k, equal to j on canonical residues.
# Q2 is idempotent on integers and identity on Z/2.
# Pair traceability differs from single-value reconstruction.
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
        for k in range(1, 17):

            def Q(i, k=k):
                return -i % k

            def power(i, n):
                for _ in range(n):
                    i = Q(i)
                return i

            check(
                f"iteration {k}",
                all(
                    power(i, n) == ((-1) ** n * i) % k
                    for i in range(-100, 101)
                    for n in range(1, 13)
                ),
            )
            check(f"fixed {k}", sum(Q(i) == i for i in range(k)) == m.gcd(2, k))
            check(f"cycles {k}", sum(Q(i) > i for i in range(k)) == (k - m.gcd(2, k)) // 2)
            for n in [*range(1, 33), 96, 99]:
                D = range(n)
                v = [Q(i) for i in D]
                counts = [v.count(i) for i in range(k)]
                f = sum(v[(i + j) % n] != (v[i] + v[j]) % k for i in D for j in D)
                h = [i for i in D if v[n - 1 - i] == v[i]]
                classes = [i for i in range(k) if (2 * i - n + 1) % k == 0]
                label = f"N={n} k={k}"
                check(
                    label + " preimages",
                    counts == [n // k + int((-i) % k < n % k) for i in range(k)],
                )
                check(label + " uniform", (len(set(counts)) == 1) == (n % k == 0))
                check(label + " compatibility", (f == 0) == (n == 1 or n % k == 0))
                check(label + " F", f == (n * (n - 1) // 2 if n % k else 0))
                check(
                    label + " mirror",
                    h == [i for i in D if i % k in classes]
                    and len(h) == sum(max(0, 1 + (n - 1 - i) // k) for i in classes),
                )
                if k == 2:
                    check(
                        label + " parity", v == [j % 2 for j in D] and len(h) == (n if n % 2 else 0)
                    )
                if k == 9 and n in (96, 99):
                    check(label + " sums", sum(v) == (390 if n == 96 else 396))
                    check(
                        label + " agreements",
                        h == list(range(7, 96, 9) if n == 96 else range(4, 99, 9)),
                    )
                    check(
                        label + " trace",
                        min(counts) > 1
                        and all((j + x) % 9 == 0 and (j + x + 1) % 9 != 0 for j, x in enumerate(v)),
                    )
        check("wrap comparisons", [(0 - (-95 % 9) - i) % 9 for i in (0, 1, 8)] == [5, 4, 6])
        check("padding", [-i % 9 for i in (96, 97, 98)] == [3, 2, 1])
        check("Q3 bridge arithmetic", all((j - 95) % 3 == (j - 98) % 3 for j in range(96)))


if __name__ == "__main__":
    unittest.main()
