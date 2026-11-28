"""Validação do agrostat.

Três tipos de referência, em ordem de força:
  1. Resultado publicado (saída do R para conjuntos de dados clássicos; tabelas impressas de valores críticos).
  2. Implementação independente (fórmulas clássicas de livro, otimização direta da verossimilhança,
     funções do scipy escritas por terceiros).
  3. Recuperação de parâmetros conhecidos em dados simulados.
Rodar: python -m pytest validacao -q
"""

import os
import sys
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, special, stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agrostat as ag  # noqa: E402
from agrostat import comparacoes as cp  # noqa: E402
from agrostat import glm, poder, regressao as rg  # noqa: E402
from agrostat.diagnostico import _nao_aditividade  # noqa: E402

RNG = np.random.default_rng(20261128)

# ----------------------------------------------------------------------------- 1. resultados publicados

PLANT = pd.DataFrame({
    "peso": [4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14,
             4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69,
             6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26],
    "grupo": ["ctrl"] * 10 + ["trt1"] * 10 + ["trt2"] * 10,
})


def test_plantgrowth_anova_igual_ao_R():
    # R: summary(aov(weight ~ group, PlantGrowth)) -> F = 4.846, p = 0.01591; SQ 3.766 e 10.492
    r = ag.dic(PLANT, "peso", "grupo")
    ln = r.linha("grupo")
    assert ln.gl == 2 and r.linha("Resíduo").gl == 27
    assert ln.sq == pytest.approx(3.76634, abs=1e-5)
    assert r.linha("Resíduo").sq == pytest.approx(10.49209, abs=1e-5)
    assert ln.f == pytest.approx(4.846, abs=1e-3)
    assert ln.p == pytest.approx(0.01591, abs=1e-5)


def test_plantgrowth_tukey_igual_ao_R():
    # R: TukeyHSD(aov(weight ~ group, PlantGrowth))
    esperado = {("trt1", "ctrl"): (-0.371, -1.0622161, 0.3202161, 0.3908711),
                ("trt2", "ctrl"): (0.494, -0.1972161, 1.1852161, 0.1979960),
                ("trt2", "trt1"): (0.865, 0.1737839, 1.5562161, 0.0120064)}
    t = ag.tukey(ag.medias(ag.dic(PLANT, "peso", "grupo"), "grupo"))
    for p in t.pares:
        d, li, ls, pv = esperado[(p.a, p.b)]
        assert p.diferenca == pytest.approx(d, abs=1e-6)
        assert p.li == pytest.approx(li, abs=1e-5)
        assert p.ls == pytest.approx(ls, abs=1e-5)
        assert p.p == pytest.approx(pv, abs=2e-5)
    assert t.letras == {"ctrl": "ab", "trt1": "b", "trt2": "a"}


@pytest.mark.parametrize("k,gl,q", [(3, 12, 3.77), (4, 20, 3.96), (5, 15, 4.37), (2, 10, 3.15), (6, 30, 4.30)])
def test_tukey_q_critico_tabela(k, gl, q):
    # Tabela da amplitude estudentizada, α = 0,05 (duas casas)
    assert stats.studentized_range.ppf(0.95, k, gl) == pytest.approx(q, abs=0.006)


@pytest.mark.parametrize("m,gl,d", [(3, 20, 2.54), (2, 12, 2.50), (4, 30, 2.58), (5, 60, 2.58)])
def test_dunnett_critico_tabela(m, gl, d):
    # Tabela de Dunnett bilateral, α = 0,05 (m comparações com o controle)
    assert cp.dunnett_critico(m, gl) == pytest.approx(d, abs=0.006)


# ----------------------------------------------------------------------------- 2. implementações independentes

def test_dunnett_igual_scipy():
    grupos = [RNG.normal(10 + i * 0.6, 1.0, 6) for i in range(4)]
    df = pd.DataFrame({"y": np.concatenate(grupos), "t": np.repeat(["c", "a", "b", "d"], 6)})
    res = ag.dunnett(ag.medias(ag.dic(df, "y", "t"), "t"), "c")
    ref = stats.dunnett(grupos[1], grupos[2], grupos[3], control=grupos[0])
    ordem = {"a": 0, "b": 1, "d": 2}
    for p in res.pares:
        assert p.p == pytest.approx(ref.pvalue[ordem[p.a]], abs=2e-3)
        assert p.li == pytest.approx(ref.confidence_interval().low[ordem[p.a]], abs=2e-3)


def test_tukey_igual_scipy_aleatorio():
    grupos = [RNG.normal(20 + i, 2.0, 5) for i in range(5)]
    df = pd.DataFrame({"y": np.concatenate(grupos), "t": np.repeat(list("ABCDE"), 5)})
    t = ag.tukey(ag.medias(ag.dic(df, "y", "t"), "t"))
    ref = stats.tukey_hsd(*grupos).pvalue
    idx = {c: i for i, c in enumerate("ABCDE")}
    for p in t.pares:
        assert p.p == pytest.approx(ref[idx[p.a], idx[p.b]], abs=1e-6)


def _dbc_simulado(t=5, b=4, efeito=1.0):
    trat = [f"T{i}" for i in range(t)]
    linhas = [(tr, f"B{j}", 50 + efeito * i + 2 * j + RNG.normal(0, 2)) for (i, tr), j in product(enumerate(trat), range(b))]
    return pd.DataFrame(linhas, columns=["trat", "bloco", "y"])


def test_dbc_formulas_classicas():
    df = _dbc_simulado()
    r = ag.dbc(df, "y", "trat", "bloco")
    t, b = 5, 4
    mg = df.y.mean()
    sq_t = b * np.sum((df.groupby("trat").y.mean() - mg) ** 2)
    sq_b = t * np.sum((df.groupby("bloco").y.mean() - mg) ** 2)
    sq_tot = np.sum((df.y - mg) ** 2)
    sq_e = sq_tot - sq_t - sq_b
    assert r.linha("trat").sq == pytest.approx(sq_t)
    assert r.linha("bloco").sq == pytest.approx(sq_b)
    assert r.linha("Resíduo").sq == pytest.approx(sq_e)
    f = (sq_t / (t - 1)) / (sq_e / ((t - 1) * (b - 1)))
    assert r.linha("trat").f == pytest.approx(f)
    assert r.cv() == pytest.approx(100 * np.sqrt(sq_e / 12) / mg)


def test_dql_formulas_classicas():
    k = 4
    trat = ["A", "B", "C", "D"]
    linhas = []
    for i, j in product(range(k), range(k)):
        tr = trat[(i + j) % k]
        linhas.append((tr, f"L{i}", f"C{j}", 30 + trat.index(tr) * 1.5 + i + 0.5 * j + RNG.normal(0, 1)))
    df = pd.DataFrame(linhas, columns=["trat", "lin", "col", "y"])
    r = ag.dql(df, "y", "trat", "lin", "col")
    mg = df.y.mean()
    sq = {f: k * np.sum((df.groupby(f).y.mean() - mg) ** 2) for f in ("trat", "lin", "col")}
    sq_e = np.sum((df.y - mg) ** 2) - sum(sq.values())
    for f in sq:
        assert r.linha(f).sq == pytest.approx(sq[f])
    assert r.linha("Resíduo").gl == (k - 1) * (k - 2)
    assert r.linha("Resíduo").sq == pytest.approx(sq_e)


def _fatorial_simulado(a=3, b=2, r=4, bloco=True, interacao=1.5):
    linhas = []
    for i, j, k in product(range(a), range(b), range(r)):
        y = 40 + 2 * i + 3 * j + interacao * i * j + (1.0 * k if bloco else 0) + RNG.normal(0, 1.5)
        linhas.append((f"A{i}", f"B{j}", f"R{k}", y))
    return pd.DataFrame(linhas, columns=["A", "B", "bl", "y"])


def test_fatorial_dbc_formulas_classicas():
    df = _fatorial_simulado()
    r = ag.fatorial(df, "y", ["A", "B"], "bl")
    a, b, rep = 3, 2, 4
    mg = df.y.mean()
    sq_a = b * rep * np.sum((df.groupby("A").y.mean() - mg) ** 2)
    sq_b = a * rep * np.sum((df.groupby("B").y.mean() - mg) ** 2)
    sq_cel = rep * np.sum((df.groupby(["A", "B"]).y.mean() - mg) ** 2)
    sq_bl = a * b * np.sum((df.groupby("bl").y.mean() - mg) ** 2)
    assert r.linha("A").sq == pytest.approx(sq_a)
    assert r.linha("B").sq == pytest.approx(sq_b)
    assert r.linha("A:B").sq == pytest.approx(sq_cel - sq_a - sq_b)
    assert r.linha("bl").sq == pytest.approx(sq_bl)
    assert r.linha("Resíduo").gl == (a * b - 1) * (rep - 1)


def test_desdobramento_soma_igual_a_efeito_mais_interacao():
    df = _fatorial_simulado()
    r = ag.fatorial(df, "y", ["A", "B"], "bl")
    desd = ag.anova.desdobramento(r, "A", "B")
    assert sum(x["sq"] for x in desd) == pytest.approx(r.linha("A").sq + r.linha("A:B").sq)


def test_parcela_subdividida_formulas_classicas():
    a, b, rep = 3, 4, 4
    linhas = []
    erro_parcela = {(i, k): RNG.normal(0, 2.5) for i in range(a) for k in range(rep)}
    for i, j, k in product(range(a), range(b), range(rep)):
        y = 60 + 3 * i + 1.2 * j + 0.8 * k + erro_parcela[(i, k)] + RNG.normal(0, 1)
        linhas.append((f"I{i}", f"V{j}", f"B{k}", y))
    df = pd.DataFrame(linhas, columns=["irr", "var", "bl", "y"])
    r = ag.parcela_subdividida(df, "y", "irr", "var", "bl")
    mg = df.y.mean()
    sq_bl = a * b * np.sum((df.groupby("bl").y.mean() - mg) ** 2)
    sq_a = b * rep * np.sum((df.groupby("irr").y.mean() - mg) ** 2)
    sq_parc = b * np.sum((df.groupby(["irr", "bl"]).y.mean() - mg) ** 2)
    sq_ea = sq_parc - sq_a - sq_bl
    sq_b = a * rep * np.sum((df.groupby("var").y.mean() - mg) ** 2)
    sq_ab = rep * np.sum((df.groupby(["irr", "var"]).y.mean() - mg) ** 2) - sq_a - sq_b
    sq_eb = np.sum((df.y - mg) ** 2) - sq_bl - sq_a - sq_ea - sq_b - sq_ab
    assert r.linha("Erro a").sq == pytest.approx(sq_ea)
    assert r.linha("Erro b").sq == pytest.approx(sq_eb)
    assert r.linha("Erro a").gl == (rep - 1) * (a - 1)
    assert r.linha("Erro b").gl == a * (b - 1) * (rep - 1)
    assert r.linha("irr").f == pytest.approx((sq_a / (a - 1)) / (sq_ea / ((rep - 1) * (a - 1))))
    assert r.linha("irr").erro == "Erro a"
    assert r.linha("var").erro == "Erro b"
    assert r.linha("irr:var").f == pytest.approx((sq_ab / ((a - 1) * (b - 1))) / (sq_eb / (a * (b - 1) * (rep - 1))))
    # médias da parcela usam o Erro a
    tm = ag.medias(r, "irr")
    assert tm.nome_erro == "Erro a" and tm.n == b * rep


def test_faixas_tres_erros():
    a, b, rep = 3, 3, 4
    linhas = [(f"A{i}", f"B{j}", f"R{k}", 10 + i + j + 0.5 * k + RNG.normal(0, 1))
              for i, j, k in product(range(a), range(b), range(rep))]
    df = pd.DataFrame(linhas, columns=["A", "B", "bl", "y"])
    r = ag.faixas(df, "y", "A", "B", "bl")
    assert r.linha("A").erro == "Erro a" and r.linha("B").erro == "Erro b" and r.linha("A:B").erro == "Erro c"
    assert r.linha("Erro a").gl == (a - 1) * (rep - 1)
    assert r.linha("Erro b").gl == (b - 1) * (rep - 1)
    assert r.linha("Erro c").gl == (a - 1) * (b - 1) * (rep - 1)


def test_fatorial_adicional_decomposicao():
    df = _fatorial_simulado(a=2, b=3, r=4)
    ad = pd.DataFrame({"A": "test", "B": "test", "bl": [f"R{k}" for k in range(4)],
                       "y": 35 + np.arange(4) + RNG.normal(0, 1.5, 4)})
    tudo = pd.concat([df, ad], ignore_index=True)
    r = ag.fatorial_adicional(tudo, "y", "A", "B", "test", "bl")
    soma = sum(r.linha(f).sq for f in ("A", "B", "A:B", "Fatorial vs. Adicional"))
    assert soma == pytest.approx(r.linha("Tratamentos").sq)
    n1, n2 = len(df), len(ad)
    sq_contraste = n1 * n2 / (n1 + n2) * (df.y.mean() - ad.y.mean()) ** 2
    assert r.linha("Fatorial vs. Adicional").sq == pytest.approx(sq_contraste)
    assert r.linha("Fatorial vs. Adicional").gl == 1


def test_regressao_igual_polinomios_ortogonais():
    doses = [0, 50, 100, 150]
    linhas = [(str(d), f"B{j}", 20 + 0.12 * d - 0.0005 * d ** 2 + RNG.normal(0, 1)) for d in doses for j in range(4)]
    df = pd.DataFrame(linhas, columns=["dose", "bl", "y"])
    r = ag.dbc(df, "y", "dose", "bl")
    reg = rg.regressao_polinomial(r, "dose")
    m = df.groupby("dose", sort=False).y.mean().reindex(["0", "50", "100", "150"]).to_numpy()
    c_lin, c_quad = np.array([-3, -1, 1, 3]), np.array([1, -1, -1, 1])
    sq_lin = 4 * (c_lin @ m) ** 2 / np.sum(c_lin ** 2)
    sq_quad = 4 * (c_quad @ m) ** 2 / np.sum(c_quad ** 2)
    assert reg.decomposicao[0]["sq"] == pytest.approx(sq_lin)
    assert reg.decomposicao[1]["sq"] == pytest.approx(sq_quad)
    # coeficientes = mínimos quadrados nas observações individuais (DBC balanceado)
    x = df.dose.astype(float).to_numpy()
    X = np.column_stack([np.ones_like(x), x, x ** 2])
    b_ind, *_ = np.linalg.lstsq(X, df.y.to_numpy(), rcond=None)
    assert np.allclose(reg.modelos[2].coef, b_ind)


def test_ponto_otimo_quadratico():
    doses = np.array([0, 40, 80, 120, 160, 200])
    linhas = [(str(d), f"B{j}", 3000 + 20 * d - 0.05 * d ** 2 + RNG.normal(0, 30)) for d in doses for j in range(4)]
    df = pd.DataFrame(linhas, columns=["dose", "bl", "y"])
    reg = rg.regressao_polinomial(ag.dbc(df, "y", "dose", "bl"), "dose")
    po = rg.ponto_otimo(reg.modelos[2], (0, 200))
    assert po.x == pytest.approx(200, rel=0.05)    # verdadeiro: -20/(2·-0,05) = 200
    mee = rg.ponto_otimo(reg.modelos[2], (0, 200), razao_precos=4.0)
    assert mee.x == pytest.approx((4 - 20) / (2 * -0.05), rel=0.06)   # 160
    assert mee.x < po.x


def test_log_logistico4_recupera_parametros():
    doses = np.repeat([0, 10, 20, 40, 80, 160, 320], 4).astype(float)
    b, c, d, e = 2.0, 5.0, 100.0, 45.0
    xp = np.where(doses > 0, doses, 1.0)
    y = np.where(doses > 0, c + (d - c) / (1 + np.exp(b * (np.log(xp) - np.log(e)))), d)
    y = y + RNG.normal(0, 2, len(doses))
    aj = rg.log_logistico4(doses, y, ed=(50, 90))
    assert aj.parametros["e"] == pytest.approx(e, rel=0.08)
    assert aj.ic["e"][0] < e < aj.ic["e"][1]
    assert aj.derivados["ED90"]["valor"] == pytest.approx(e * 9 ** (1 / b), rel=0.15)


def test_linear_plato_recupera_juncao():
    x = np.repeat([0, 30, 60, 90, 120, 150, 180], 4).astype(float)
    y = 2.0 + 0.04 * np.minimum(x, 100) + RNG.normal(0, 0.1, len(x))
    aj = rg.linear_plato(x, y)
    assert aj.parametros["x0"] == pytest.approx(100, rel=0.08)


def _negll_binom(beta, X, k, n):
    eta = X @ beta
    return -np.sum(k * eta - n * np.logaddexp(0, eta))


def test_glm_binomial_igual_otimizacao_direta():
    trat = np.repeat(["T0", "T1", "T2", "T3"], 5)
    bloco = np.tile([f"B{j}" for j in range(5)], 4)
    p = {"T0": 0.4, "T1": 0.55, "T2": 0.7, "T3": 0.8}
    n = np.full(20, 25)
    k = np.array([RNG.binomial(25, p[t]) for t in trat])
    df = pd.DataFrame({"trat": trat, "bl": bloco, "germ": k, "tot": n})
    r = glm.glm_tratamentos(df, "trat", "binomial", "germ", "tot", bloco="bl")
    X, _ = glm._matriz(df[["bl", "trat"]].astype(str), ["bl", "trat"])
    opt = optimize.minimize(_negll_binom, np.zeros(X.shape[1]), args=(X, k, n), method="BFGS", options={"gtol": 1e-10})
    mu = special.expit(X @ opt.x)
    dev_ref = 2 * np.sum(special.xlogy(k, k / (n * mu)) + special.xlogy(n - k, (n - k) / (n * (1 - mu))))
    assert r.desvio == pytest.approx(dev_ref, rel=1e-6)
    X0, _ = glm._matriz(df[["bl"]].astype(str), ["bl"])
    opt0 = optimize.minimize(_negll_binom, np.zeros(X0.shape[1]), args=(X0, k, n), method="BFGS",
                             options={"gtol": 1e-10})
    lr = 2 * (opt0.fun - opt.fun)
    if r.teste["tipo"].startswith("Razão"):
        assert r.teste["estatistica"] == pytest.approx(lr, rel=1e-5)


def test_glm_poisson_igual_otimizacao_direta():
    trat = np.repeat(["A", "B", "C"], 6)
    lam = {"A": 3.0, "B": 6.0, "C": 9.0}
    area = RNG.uniform(0.5, 2.0, 18)
    y = np.array([RNG.poisson(lam[t] * a) for t, a in zip(trat, area)])
    df = pd.DataFrame({"t": trat, "n": y, "area": area})
    r = glm.glm_tratamentos(df, "t", "poisson", contagem="n", exposicao="area")
    X, _ = glm._matriz(df[["t"]].astype(str), ["t"])
    off = np.log(area)
    f = lambda b: -np.sum(y * (X @ b + off) - np.exp(X @ b + off))  # noqa: E731
    opt = optimize.minimize(f, np.zeros(3), method="BFGS", options={"gtol": 1e-10})
    taxas = np.exp(X[[0, 6, 12]] @ opt.x)
    assert np.allclose(r.estimativas, taxas, rtol=1e-5)


def test_nao_aditividade_igual_regressao():
    df = _dbc_simulado(t=5, b=4)
    r = ag.dbc(df, "y", "trat", "bloco")
    p = _nao_aditividade(r)
    tab = df.pivot_table(index="trat", columns="bloco", values="y").to_numpy()
    mg = tab.mean()
    a = tab.mean(1) - mg
    b = tab.mean(0) - mg
    resid = tab - mg - a[:, None] - b[None, :]
    z = np.outer(a, b).ravel()
    theta = (resid.ravel() @ z) / (z @ z)
    sq_na = theta ** 2 * (z @ z)
    sq_r = np.sum(resid ** 2) - sq_na
    f = sq_na / (sq_r / (4 * 3 - 1))
    assert p == pytest.approx(stats.f.sf(f, 1, 11))


# ----------------------------------------------------------------------------- 3. propriedades

def test_scott_knott_separa_grupos_obvios():
    tm = ag.anova.TabelaMedias(["a", "b", "c", "d", "e", "f"], np.array([10, 10.3, 10.1, 20, 20.4, 20.2]),
                               4, 1.0, 18, "Resíduo")
    sk = cp.scott_knott(tm)
    assert sk.letras["d"] == sk.letras["e"] == sk.letras["f"] == "a"
    assert sk.letras["a"] == sk.letras["b"] == sk.letras["c"] == "b"


def test_scott_knott_medias_iguais_um_grupo():
    tm = ag.anova.TabelaMedias(list("abcdefgh"), np.array([10, 10.1, 9.9, 10.05, 10.2, 9.95, 10.1, 10]),
                               4, 4.0, 24, "Resíduo")
    assert set(cp.scott_knott(tm).letras.values()) == {"a"}


def test_letras_cld_padroes():
    niveis = ["A", "B", "C", "D"]
    medias = [10, 8, 6, 4]
    # A≠C, A≠D, B≠D  -> A:a, B:ab, C:bc, D:c
    dif = {frozenset(p) for p in [("A", "C"), ("A", "D"), ("B", "D")]}
    assert cp.letras_cld(niveis, medias, dif) == {"A": "a", "B": "ab", "C": "bc", "D": "c"}
    assert cp.letras_cld(niveis, medias, set()) == {k: "a" for k in niveis}


def test_contraste_e_ortogonalidade():
    tm = ag.medias(ag.dic(PLANT, "peso", "grupo"), "grupo")
    c = cp.contraste(tm, {"ctrl": -1, "trt1": 0.5, "trt2": 0.5})
    assert c.estimativa == pytest.approx((4.661 + 5.526) / 2 - 5.032)
    assert cp.ortogonais([{"ctrl": -2, "trt1": 1, "trt2": 1}, {"ctrl": 0, "trt1": -1, "trt2": 1}])


def test_tabela_de_repeticoes():
    tab = poder.tabela_repeticoes()
    assert tab[15][20] == 10 and tab[10][10] == 17 and tab[20][30] == 9 and tab[30][10] == 143


def test_dados_desbalanceados_sao_recusados():
    df = _dbc_simulado().iloc[:-1]
    with pytest.raises(ag.nucleo.DadosInvalidos):
        ag.dbc(df, "y", "trat", "bloco")


def test_subamostras_em_dbc_sao_recusadas():
    df = pd.concat([_dbc_simulado(), _dbc_simulado()])
    with pytest.raises(ag.nucleo.DadosInvalidos, match="subamostras"):
        ag.dbc(df, "y", "trat", "bloco")


def test_pipeline_ponta_a_ponta(tmp_path):
    from agrostat.pipeline import analisar
    doses = [0, 50, 100, 150, 200]
    linhas = [(str(d), f"B{j}", 3 + 0.03 * d - 0.0001 * d ** 2 + RNG.normal(0, 0.25)) for d in doses for j in range(4)]
    pd.DataFrame(linhas, columns=["dose", "bloco", "ms"]).to_csv(tmp_path / "d.csv", index=False)
    cfg = {"dados": "d.csv", "delineamento": "dbc", "resposta": "ms", "tratamento": "dose", "bloco": "bloco",
           "quantitativos": ["dose"], "unidade": "g planta⁻¹", "rotulo": "Massa seca (g planta⁻¹)"}
    out = analisar(cfg, str(tmp_path / "saida"), base=str(tmp_path))
    assert (tmp_path / "saida" / "relatorio.md").exists()
    assert (tmp_path / "saida" / "figuras" / "dose_regressao.png").exists()
    assert out["regressoes"]["dose"]["grau_recomendado"] in (1, 2)


# ----------------------------------------------------------------------------- 4. conteúdo dos relatórios

EXEMPLOS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exemplos")


def _rodar_exemplo(nome, tmp_path):
    import json as _j
    from agrostat.pipeline import analisar
    with open(os.path.join(EXEMPLOS, f"{nome}.json"), encoding="utf-8") as fh:
        cfg = _j.load(fh)
    out = analisar(cfg, str(tmp_path / nome), base=EXEMPLOS)
    with open(tmp_path / nome / "relatorio.md", encoding="utf-8") as fh:
        return out, fh.read()


def test_relatorio_doses_tem_regressao_e_dose_otima(tmp_path):
    out, md = _rodar_exemplo("doses_dbc", tmp_path)
    assert "#### Regressão" in md and "Modelo recomendado" in md
    assert "máxima eficiência técnica" in md
    assert out["regressoes"]["dose_mL_L"]["grau_recomendado"] == 2
    assert "p = <" not in md and "W = 0." not in md


def test_relatorio_fatorial_desdobra_e_contextualiza(tmp_path):
    out, md = _rodar_exemplo("fatorial_dbc", tmp_path)
    assert "desdobramento" in md
    assert all(", com " in f for f in out["frases"])
    assert "p = <" not in md


def test_relatorio_germinacao(tmp_path):
    out, md = _rodar_exemplo("germinacao", tmp_path)
    assert "Proporção estimada" in md and "p = <" not in md


def test_bloco_da_subdividida_testado_no_erro_a():
    a, b, rep = 2, 3, 4
    linhas = [(f"I{i}", f"V{j}", f"B{k}", 10 + i + j + k + RNG.normal(0, 1))
              for i, j, k in product(range(a), range(b), range(rep))]
    r = ag.parcela_subdividida(pd.DataFrame(linhas, columns=["A", "B", "bl", "y"]), "y", "A", "B", "bl")
    assert r.linha("bl").erro == "Erro a"


def test_fatorial_adicional_pipeline(tmp_path):
    from agrostat.pipeline import analisar
    df = _fatorial_simulado(a=2, b=3, r=4)
    ad = pd.DataFrame({"A": "test", "B": "test", "bl": [f"R{k}" for k in range(4)], "y": 30 + RNG.normal(0, 1, 4)})
    pd.concat([df, ad]).to_csv(tmp_path / "d.csv", index=False)
    out = analisar({"dados": "d.csv", "delineamento": "fatorial_adicional", "resposta": "y", "fatores": ["A", "B"],
                    "adicional": "test", "bloco": "bl"}, str(tmp_path / "s"), base=str(tmp_path))
    assert any("adicional" in f for f in out["frases"])
