"""Validação dos módulos da versão 1.1: ANCOVA, diagnóstico gráfico (envelope, lineup, half-normal),
gráfico de estimação e conteúdo dos relatórios."""

import json
import os
import sys
from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agrostat as ag  # noqa: E402
from agrostat import ancova as an  # noqa: E402
from agrostat import diagnostico as dg  # noqa: E402
from agrostat import glm  # noqa: E402

EXEMPLOS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exemplos")
RNG = np.random.default_rng(11)


# ----------------------------------------------------------------------------- ANCOVA × fórmulas clássicas

def _dados_ancova(t=4, r=5, bloco=False, inclinacao=0.8):
    efeito_t = np.linspace(0, 3, t)
    efeito_b = np.linspace(-1, 1, r)
    linhas = []
    for i, j in product(range(t), range(r)):
        x = 10 + RNG.normal(0, 2) + (efeito_b[j] if bloco else 0)
        y = 20 + efeito_t[i] + inclinacao * (x - 10) + (efeito_b[j] if bloco else 0) + RNG.normal(0, 0.7)
        linhas.append((f"T{i + 1}", f"B{j + 1}", x, y))
    return pd.DataFrame(linhas, columns=["trat", "bl", "x", "y"])


def _classica(d, bloco):
    """Somas de quadrados e produtos (Steel & Torrie; Snedecor & Cochran)."""
    t, r = d.trat.nunique(), d.groupby("trat").size().iloc[0]

    def sp(u, v):
        return float(np.sum((d[u] - d[u].mean()) * (d[v] - d[v].mean())))

    def entre(col_g, u, v):
        g = d.groupby(col_g)
        return float(np.sum(g.size() * (g[u].mean() - d[u].mean()) * (g[v].mean() - d[v].mean())))

    tot = {k: sp(*k) for k in [("x", "x"), ("x", "y"), ("y", "y")]}
    T = {k: entre("trat", *k) for k in tot}
    B = {k: entre("bl", *k) if bloco else 0.0 for k in tot}
    E = {k: tot[k] - T[k] - B[k] for k in tot}
    b = E[("x", "y")] / E[("x", "x")]
    sqe = E[("y", "y")] - E[("x", "y")] ** 2 / E[("x", "x")]
    gle = (t - 1) * (r - 1) - 1 if bloco else t * (r - 1) - 1
    S = {k: T[k] + E[k] for k in tot}
    sqt = (S[("y", "y")] - S[("x", "y")] ** 2 / S[("x", "x")]) - sqe
    xm = d.groupby("trat")["x"].mean()
    ym = d.groupby("trat")["y"].mean()
    aj = ym - b * (xm - d.x.mean())
    qme = sqe / gle
    epd = {frozenset((a, c)): np.sqrt(qme * (2 / r + (xm[a] - xm[c]) ** 2 / E[("x", "x")]))
           for a, c in combinations(xm.index, 2)}
    return dict(b=b, sqe=sqe, gle=gle, sqt=sqt, sqcov=E[("x", "y")] ** 2 / E[("x", "x")], aj=aj, epd=epd, qme=qme)


@pytest.mark.parametrize("bloco", [False, True])
def test_ancova_formulas_classicas(bloco):
    d = _dados_ancova(bloco=bloco)
    c = _classica(d, bloco)
    res = an.ancova(d, "y", ["trat"], "x", bloco="bl" if bloco else None)
    linhas = {ln["fonte"]: ln for ln in res.tabela}
    assert res.coef_cov == pytest.approx(c["b"], rel=1e-9)
    assert res.gl_res == c["gle"]
    assert res.qm_res == pytest.approx(c["qme"], rel=1e-9)
    assert linhas["trat"]["sq"] == pytest.approx(c["sqt"], rel=1e-9)
    assert linhas["x (covariável)"]["sq"] == pytest.approx(c["sqcov"], rel=1e-9)
    ma = an.medias_ajustadas(res, "trat")
    for nv, m in zip(ma.niveis, ma.medias):
        assert m == pytest.approx(c["aj"][nv], rel=1e-9)
    q = stats.studentized_range.ppf(0.95, len(ma.niveis), ma.gl)
    for p in ma.pares:      # IC de Tukey-Kramer = dif ± q/√2 · EPD
        epd = (p.ls - p.li) / (2 * q / np.sqrt(2))
        assert epd == pytest.approx(c["epd"][frozenset((p.a, p.b))], rel=1e-7)


def test_ancova_paralelismo_e_covariavel_afetada():
    d = _dados_ancova(t=3, r=8)
    res = an.ancova(d, "y", ["trat"], "x")
    # paralelismo: F entre reta comum e retas separadas (DIC)
    sq_sep = 0.0
    for _, g in d.groupby("trat"):
        sxx = np.sum((g.x - g.x.mean()) ** 2)
        sxy = np.sum((g.x - g.x.mean()) * (g.y - g.y.mean()))
        sq_sep += np.sum((g.y - g.y.mean()) ** 2) - sxy ** 2 / sxx
    c = _classica(d, False)
    f = ((c["sqe"] - sq_sep) / 2) / (sq_sep / (len(d) - 6))
    assert res.paralelismo_p == pytest.approx(stats.f.sf(f, 2, len(d) - 6), rel=1e-7)
    p_cov = stats.f_oneway(*[g.x.to_numpy() for _, g in d.groupby("trat")]).pvalue
    assert res.trat_na_covariavel_p == pytest.approx(p_cov, rel=1e-7)


def test_ancova_alerta_covariavel_afetada_pelo_tratamento():
    d = _dados_ancova(t=3, r=6)
    d["x"] = d["x"] + d["trat"].map({"T1": 0, "T2": 4, "T3": 8})
    res = an.ancova(d, "y", ["trat"], "x")
    assert res.trat_na_covariavel_p < 0.05
    assert any("difere entre tratamentos" in a for a in res.alertas)


# ----------------------------------------------------------------------------- envelope e lineup

def _modelo_dic(t=5, r=4, erro=None):
    X = np.kron(np.eye(t), np.ones((r, 1)))
    e = erro if erro is not None else RNG.normal(0, 1, t * r)
    y = X @ np.arange(t) + e
    P = X @ np.linalg.pinv(X)
    aj = P @ y
    return X, y - aj, aj, t * (r - 1)


def test_envelope_limite_acaso_e_determinismo():
    X, res, aj, gl = _modelo_dic()
    e1 = dg.envelope_normal(res, X, gl, n_sim=199)
    e2 = dg.envelope_normal(res, X, gl, n_sim=199)
    assert e1.limite_acaso == 3                      # n = 20: ceil(1 + 2·√0,95)
    assert np.array_equal(e1.li, e2.li) and e1.fora == e2.fora
    assert np.all(e1.li <= e1.mediana) and np.all(e1.mediana <= e1.ls)


def test_envelope_calibrado_sob_normalidade():
    # sob o modelo correto, cada estatística de ordem cai fora em ~5% dos conjuntos
    foras = [dg.envelope_normal(_modelo_dic()[1], _modelo_dic()[0], 15, n_sim=199).fora for _ in range(150)]
    assert 0.6 <= np.mean(foras) <= 1.6


def test_envelope_detecta_assimetria_forte():
    adequados = []
    for _ in range(15):
        X, res, aj, gl = _modelo_dic(t=6, r=8, erro=RNG.lognormal(0, 1.2, 48))
        adequados.append(dg.envelope_normal(res, X, gl, n_sim=199).adequado)
    assert np.mean(adequados) <= 0.3


def test_lineup_contem_o_grafico_real():
    X, res, aj, gl = _modelo_dic()
    lu = dg.lineup(res, aj, X, gl)
    assert len(lu.paineis) == 20 and 1 <= lu.posicao_real <= 20
    fit, r = lu.paineis[lu.posicao_real - 1]
    assert np.array_equal(r, res) and np.array_equal(fit, aj)
    for k, (f2, r2) in enumerate(lu.paineis):
        if k != lu.posicao_real - 1:
            assert np.allclose(X.T @ r2, 0)          # simulados também são resíduos do mesmo modelo


# ----------------------------------------------------------------------------- half-normal do GLM

def _binomial(sobre: bool):
    linhas = []
    for i, j in product(range(4), range(6)):
        p = [0.5, 0.6, 0.7, 0.8][i]
        if sobre:
            p = RNG.beta(p * 2, (1 - p) * 2)            # beta-binomial: superdispersão forte
            k = RNG.binomial(50, p)
        else:
            k = int(round(50 * p))                    # contagens "perfeitas": subdispersão
        linhas.append((f"S{i}", f"B{j}", k, 50))
    return pd.DataFrame(linhas, columns=["s", "bl", "k", "n"])


def test_half_normal_superdispersao():
    r = glm.glm_tratamentos(_binomial(True), "s", "binomial", sucessos="k", total="n")
    assert r.envelope["acima"] > r.envelope["limite_acaso"]
    assert any("acima do envelope" in a for a in r.alertas)


def test_half_normal_subdispersao():
    r = glm.glm_tratamentos(_binomial(False), "s", "binomial", sucessos="k", total="n")
    assert r.envelope["acima"] == 0 and r.envelope["abaixo"] > 0
    assert not any("acima do envelope" in a for a in r.alertas)


# ----------------------------------------------------------------------------- gráficos e relatórios

def _rodar(nome, tmp_path, **extra):
    from agrostat.pipeline import analisar
    with open(os.path.join(EXEMPLOS, f"{nome}.json"), encoding="utf-8") as fh:
        cfg = {**json.load(fh), **extra}
    out = analisar(cfg, str(tmp_path / nome), base=EXEMPLOS)
    with open(tmp_path / nome / "relatorio.md", encoding="utf-8") as fh:
        return out, fh.read(), tmp_path / nome


def test_relatorio_ancova(tmp_path):
    out, md, pasta = _rodar("ancova_dbc", tmp_path)
    assert "tipo II" in md and "paralelismo" in md.lower()
    assert "reduziu a variância residual" in md
    assert "ajustad" in md and "p = <" not in md
    assert "Shapiro" in md                                   # perfil tcc: testes como complemento
    for fig in ("diagnostico.png", "lineup.png"):
        assert (pasta / "figuras" / fig).exists()


def test_perfil_sem_testes_omite_shapiro(tmp_path):
    _, md, _ = _rodar("ancova_dbc", tmp_path, perfil="embrapa")
    assert "Shapiro" not in md and "envelope" in md


def test_relatorio_dunnett_tem_estimacao_e_epd(tmp_path):
    out, md, pasta = _rodar("dunnett_dbc", tmp_path)
    figs = os.listdir(pasta / "figuras")
    assert any("estimacao" in f for f in figs)
    assert "EPD" in md
    assert "Bartlett" not in md


def test_lineup_resposta_escondida(tmp_path):
    _, md, _ = _rodar("fatorial_dbc", tmp_path)
    assert "<details>" in md and "lineup" in md.lower()


def test_relatorio_glm_tem_half_normal(tmp_path):
    _, md, pasta = _rodar("germinacao", tmp_path)
    assert (pasta / "figuras" / "half_normal.png").exists()
    assert "half-normal" in md.lower()


def test_grafico_estimacao_salva(tmp_path):
    d = _dados_ancova(t=3, r=4)
    r = ag.dic(d, "y", "trat")
    tm = ag.medias(r, "trat")
    comp = ag.dunnett(tm, "T1")
    from agrostat.graficos import grafico_estimacao
    arq = tmp_path / "e.png"
    grafico_estimacao(d, "trat", "y", tm.niveis, tm.medias, "T1", comp.pares, tm.gl, limiar=1.0, arquivo=str(arq))
    assert arq.exists() and arq.stat().st_size > 10_000
