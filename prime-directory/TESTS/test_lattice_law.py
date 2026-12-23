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
        G = (0.5, 1, 2, 3, 10)
        D = list(it.product(G, repeat=3))
        check("diagonal", all(close(C(i, i, i), i * i) for i in G))
        check("fixed", [i for i in G if close(C(i, i, i), i)] == [1])
        check(
            "homogeneity",
            max(abs(C(*(i * t for i in x)) - t * t * C(*x)) for x in D for t in G) < 1e-10,
        )
        check(
            "log",
            max(
                abs(m.log(C(o, a, b)) - (m.log(o) + alpha * m.log(a) + beta * m.log(b)))
                for o, a, b in D
            )
            < 1e-10,
        )
        check("equal A B", all(close(C(o, a, a), o * a) for o, a in it.product(G, repeat=2)))
        check(
            "O=1",
            all(
                abs(C(1, a, b) - m.exp(alpha * m.log(a) + beta * m.log(b))) < 1e-10
                for a, b in it.product(G, repeat=2)
            ),
        )
        for x in D:

            def f(i, h, x=x):
                return m.log(C(*(v * m.exp(h) if j == i else v for j, v in enumerate(x))))

            s = [(f(i, 0.125) - f(i, -0.125)) / 0.25 for i in range(3)]
            check(
                f"sensitivities {x}",
                max(abs(i - j) for i, j in zip(s, [1, alpha, beta])) < 1e-10
                and abs(sum(s) - 2) < 1e-10
                and abs(s[1] / s[2] - phi) < 1e-10,
            )


if __name__ == "__main__":
    unittest.main()
