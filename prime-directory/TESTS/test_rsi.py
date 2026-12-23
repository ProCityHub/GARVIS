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
        check("half life", close(m.log(0.5) / m.log(beta), 0.7202100452062782))
        check("ten steps", abs(beta**10 - 6.610696135189598e-5) < 1e-17)
        for r, c in it.product((0.01, 0.5, 2, 10, 100), (0.5, 1, 2)):
            x = r
            for i in range(1, 21):
                y = x**beta * c**alpha
                label = f"{r} {c} step {i}"
                check("closed " + label, close(y, r ** (beta**i) * c ** (1 - beta**i)))
                if r == c:
                    if y != c:
                        print(
                            "STRICT FAIL fixed point",
                            label,
                            repr(y),
                            "Run 005 retained 1.9999999999999998",
                        )
                    check("fixed within rounding " + label, abs(y - c) <= m.ulp(c))
                else:
                    check("monotone " + label, min(x, c) < y < max(x, c))
                check("log " + label, abs(m.log(y / c) - beta**i * m.log(r / c)) < 1e-14)
                x = y
            check("target " + str((r, c)), abs(x / c - 1) < 2.4e-8)


if __name__ == "__main__":
    unittest.main()
