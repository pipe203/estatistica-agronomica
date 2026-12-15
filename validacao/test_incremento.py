"""Incremento em relação ao controle: IC de Fieller para a razão de médias."""

import os
import sys

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agrostat import comparacoes as cp  # noqa: E402
from agrostat.anova import TabelaMedias  # noqa: E402

RNG = np.random.default_rng(5)


def _tm(medias, n=5, qm=9.0, gl=16):
    return TabelaMedias(["C"] + [f"T{i}" for i in range(1, len(medias))], np.array(medias, float), n, qm, gl, "Resíduo")


def test_limites_satisfazem_a_igualdade_de_fieller():
    tm = _tm([10, 21, 12, 7])
    q = cp.dunnett_critico(3, tm.gl)
    v = tm.qm / tm.n
    for inc, mt in zip(cp.incremento(tm, "C"), tm.medias[1:]):
        assert inc.pct == pytest.approx(100 * (mt / 10 - 1))
        for lim in (inc.li, inc.ls):
            rho = 1 + lim / 100
            assert (mt - rho * 10) ** 2 == pytest.approx(q ** 2 * v * (1 + rho ** 2), rel=1e-9)


def test_exclui_zero_se_e_somente_se_dunnett_significativo():
    for _ in range(40):
        tm = _tm(list(10 + RNG.normal(0, 3, 5)), qm=float(RNG.uniform(2, 20)))
        dn = {p.a if p.b == "C" else p.b: p.p for p in cp.dunnett(tm, "C").pares}
        for inc in cp.incremento(tm, "C"):
            assert inc.distinguivel == (dn[inc.nivel] < 0.05)
            assert inc.p == pytest.approx(dn[inc.nivel])


def test_ic_ilimitado_quando_controle_nao_difere_de_zero():
    inc = cp.incremento(_tm([0.5, 3.0], qm=9.0), "C")[0]
    assert np.isinf(inc.li) and np.isinf(inc.ls)


def test_cobertura_nominal_de_uma_razao():
    # um tratamento, IC t de Fieller: cobertura ~95% para a razão verdadeira 1,3
    n, sigma, cobre = 6, 2.0, 0
    for _ in range(1500):
        c = RNG.normal(10, sigma, n)
        t = RNG.normal(13, sigma, n)
        qm = (np.var(c, ddof=1) + np.var(t, ddof=1)) / 2
        inc = cp.incremento(TabelaMedias(["C", "T"], np.array([c.mean(), t.mean()]), n, qm, 2 * n - 2, "r"), "C",
                            simultaneo=False)[0]
        cobre += inc.li <= 30 <= inc.ls
    assert 0.93 <= cobre / 1500 <= 0.97
