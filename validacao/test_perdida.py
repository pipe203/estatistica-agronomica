"""DIC e DBC com parcelas perdidas: contra o motor (dados completos), contra as fórmulas clássicas de parcela perdida
(Yates; Gomez & Gomez, 1984, cap. 7) e contra scipy (Tukey-Kramer e Dunnett com n desiguais)."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agrostat as ag  # noqa: E402
from agrostat import comparacoes as cp  # noqa: E402
from agrostat import desbalanceado as db  # noqa: E402

EXEMPLOS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exemplos")
RNG = np.random.default_rng(17)


def _exemplo():
    return pd.read_csv(os.path.join(EXEMPLOS, "dunnett_dbc.csv"))


def test_completo_igual_ao_motor():
    d = _exemplo()
    r = db.dbc_perdida(d, "ms_g", "tratamento", "bloco")
    e = ag.dbc(d, "ms_g", "tratamento", "bloco")
    tm = ag.medias(e, "tratamento")
    for fonte in ("tratamento", "bloco"):
        assert r.linha(fonte)["f"] == pytest.approx(e.linha(fonte).f, rel=1e-10)
    assert r.qm == pytest.approx(e.linha(ag.anova.RESIDUO).qm, rel=1e-10) and r.perdidas == 0
    assert np.allclose(r.medias, [tm.medias[tm.niveis.index(v)] for v in r.niveis])
    assert np.allclose(r.ep, tm.ep)
    tk = {frozenset((p.a, p.b)): p for p in cp.tukey(tm).pares}
    for p in db.tukey_kramer(r).pares:
        q = tk[frozenset((p.a, p.b))]
        assert p.p == pytest.approx(q.p, abs=1e-10)
    comp, crit = db.dunnett_perdida(r, "Testemunha")
    assert crit == pytest.approx(cp.dunnett_critico(3, tm.gl), abs=1e-4)
    dn = {p.a if p.b == "Testemunha" else p.b: p.p for p in cp.dunnett(tm, "Testemunha").pares}
    for p in comp.pares:
        assert p.p == pytest.approx(dn[p.a], abs=1e-4)


@pytest.mark.parametrize("linha", [3, 7, 18])
def test_uma_parcela_perdida_formulas_de_yates(linha):
    d = _exemplo()
    perd = d.loc[linha].copy()
    d.loc[linha, "ms_g"] = np.nan
    r = db.dbc_perdida(d, "ms_g", "tratamento", "bloco")
    obs = d.dropna()
    t, nb = obs.tratamento.nunique(), obs.bloco.nunique()
    T0 = obs[obs.tratamento == perd.tratamento].ms_g.sum()
    B0 = obs[obs.bloco == perd.bloco].ms_g.sum()
    G0 = obs.ms_g.sum()
    yh = (nb * B0 + t * T0 - G0) / ((nb - 1) * (t - 1))           # estimativa da parcela perdida
    aug = d.copy()
    aug.loc[linha, "ms_g"] = yh
    ea = ag.dbc(aug, "ms_g", "tratamento", "bloco")
    tma = ag.medias(ea, "tratamento")
    vies = (B0 - (t - 1) * yh) ** 2 / (t * (t - 1))                # correção da SQ de tratamentos
    assert r.perdidas == 1 and r.gl == ea.linha(ag.anova.RESIDUO).gl - 1
    assert r.linha("Resíduo")["sq"] == pytest.approx(ea.linha(ag.anova.RESIDUO).sq, rel=1e-10)
    assert r.linha("tratamento")["sq"] == pytest.approx(ea.linha("tratamento").sq - vies, rel=1e-10)
    for v in r.niveis:      # médias ajustadas = médias dos dados completados com a estimativa
        assert r.medias[r.niveis.index(v)] == pytest.approx(tma.medias[tma.niveis.index(v)], rel=1e-10)


def _dic_desigual():
    g = {"C": RNG.normal(10, 2, 6), "A": RNG.normal(13, 2, 4), "B": RNG.normal(11, 2, 5), "D": RNG.normal(9, 2, 3)}
    return g, pd.DataFrame([(k, v) for k, vs in g.items() for v in vs], columns=["t", "y"])


def test_dic_desigual_tukey_kramer_igual_ao_scipy():
    g, d = _dic_desigual()
    r = db.dbc_perdida(d, "y", "t")
    th = stats.tukey_hsd(*[g[v] for v in r.niveis])
    ic = th.confidence_interval()
    for p in db.tukey_kramer(r).pares:
        i, j = r.niveis.index(p.a), r.niveis.index(p.b)
        assert p.p == pytest.approx(th.pvalue[i, j], abs=1e-9)
        assert p.li == pytest.approx(ic.low[i, j], abs=1e-9) and p.ls == pytest.approx(ic.high[i, j], abs=1e-9)


def test_dic_desigual_dunnett_igual_ao_scipy():
    g, d = _dic_desigual()
    r = db.dbc_perdida(d, "y", "t")
    comp, _ = db.dunnett_perdida(r, "C")
    outros = [v for v in r.niveis if v != "C"]
    sd = stats.dunnett(*[g[v] for v in outros], control=g["C"], random_state=1)
    for p in comp.pares:      # os dois integram a t multivariada numericamente
        assert p.p == pytest.approx(sd.pvalue[outros.index(p.a)], abs=5e-4)


def test_incremento_coerente_com_dunnett_e_fieller():
    d = _exemplo()
    d.loc[[2, 9, 16], "ms_g"] = np.nan
    r = db.dbc_perdida(d, "ms_g", "tratamento", "bloco")
    comp, q = db.dunnett_perdida(r, "Testemunha")
    c = r.niveis.index("Testemunha")
    for inc in db.incremento_perdida(r, "Testemunha"):
        p = next(x for x in comp.pares if x.a == inc.nivel)
        assert inc.distinguivel == (p.p < 0.05)
        i = r.niveis.index(inc.nivel)
        for lim in (inc.li, inc.ls):
            rho = 1 + lim / 100
            lhs = (r.medias[i] - rho * r.medias[c]) ** 2
            rhs = q ** 2 * (r.cov[i, i] - 2 * rho * r.cov[i, c] + rho ** 2 * r.cov[c, c])
            assert lhs == pytest.approx(rhs, rel=1e-8)


def test_tratamento_sem_plantas_sai_com_alerta():
    d = _exemplo()
    d.loc[d.tratamento == "Produto B", "ms_g"] = np.nan
    r = db.dbc_perdida(d, "ms_g", "tratamento", "bloco")
    assert "Produto B" not in r.niveis and r.excluidos == ["Produto B"]
    assert any("Produto B" in a for a in r.alertas) and r.perdidas == 5


def test_muitos_tratamentos_rapido_e_coerente():
    linhas = [(f"T{t:02d}", f"R{b}", 40 + RNG.normal(0, 2)) for t in range(1, 40) for b in range(1, 6)]
    d = pd.DataFrame(linhas, columns=["trat", "bloco", "spad"])
    d.loc[RNG.choice(len(d), 13, replace=False), "spad"] = np.nan
    r = db.dbc_perdida(d, "spad", "trat", "bloco")
    comp, crit = db.dunnett_perdida(r, "T01")
    assert 2.9 < crit < 3.4 and len(comp.pares) == len(r.niveis) - 1
    assert np.mean([p.p < 0.05 for p in comp.pares]) <= 0.15      # sem efeito verdadeiro


def test_pipeline_com_parcelas_perdidas(tmp_path):
    from agrostat.pipeline import analisar
    d = _exemplo()
    d.loc[[3, 12], "ms_g"] = np.nan
    d.to_csv(tmp_path / "perdida.csv", index=False)
    cfg = {"dados": "perdida.csv", "delineamento": "dbc", "resposta": "ms_g", "tratamento": "tratamento",
           "bloco": "bloco", "controle": "Testemunha", "unidade": "g planta⁻¹", "rotulo": "Massa seca (g planta⁻¹)",
           "perfil": "tcc"}
    analisar(cfg, str(tmp_path / "saida"), base=str(tmp_path))
    md = (tmp_path / "saida" / "relatorio.md").read_text(encoding="utf-8")
    assert "parcelas perdidas" in md.lower() and "médias ajustadas" in md.lower()
    assert (tmp_path / "saida" / "figuras" / "incremento.png").exists()
    res = json.loads((tmp_path / "saida" / "resultados.json").read_text(encoding="utf-8"))
    assert res["perdidas"] == 2
