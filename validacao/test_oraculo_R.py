"""Validação contra o R: cada número de oraculo_R/referencias_R.json, gerado por oraculo_R/gerar_referencias.R
(R 4.5.1; emmeans, multcomp, car, drc, ExpDes.pt, ScottKnott), precisa sair igual do agrostat.

Para regenerar: rodar o script no RStudio e substituir o JSON. Os exemplos vêm do commit gravado no JSON.
"""

import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agrostat as ag  # noqa: E402
from agrostat import comparacoes as cp  # noqa: E402
from agrostat import glm  # noqa: E402
from agrostat.anova import RESIDUO  # noqa: E402
from agrostat.regressao import linear_plato, log_logistico4, ponto_otimo, regressao_polinomial  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
EXEMPLOS = os.path.join(os.path.dirname(AQUI), "exemplos")
with open(os.path.join(AQUI, "oraculo_R", "referencias_R.json"), encoding="utf-8") as fh:
    R = json.load(fh)

EXATO = dict(rel=1e-7, abs=1e-10)       # fórmulas fechadas: concordância de ponto flutuante
QTUKEY = dict(abs=1e-6)                 # o qtukey do R itera até ~1e-8 no quantil
# O glm do R para quando a variação relativa do desvio < 1e-8 (aqui, 3 iterações) e calcula a covariância com os
# pesos da última passada, avaliados no β anterior. Reproduzindo essa regra, os IC batem a 1e-16; o agrostat
# itera até 1e-10 e difere do R em até 1e-7 nos limites dos IC.
GLM_R = dict(abs=2e-7)
GLM_P = dict(abs=1e-6)                  # p de Tukey assintótico: herda a diferença do EP


def ler(nome):
    return pd.read_csv(os.path.join(EXEMPLOS, nome))


def linhas_r(tabela):
    return {ln["fonte"]: ln for ln in tabela}


def _sem_parenteses(s):
    s = s.strip()
    return s[1:-1] if s.startswith("(") and s.endswith(")") else s


def conferir_pares(pares, ref, chave_est="estimate", com_ic=True, tol_p=EXATO, tol_ic=QTUKEY):
    """Compara pares do agrostat (a, b, diferenca = a − b) com pares do emmeans/multcomp, em qualquer orientação."""
    assert len(pares) == len(ref)
    por_par = {frozenset((p.a, p.b)): p for p in pares}
    for r in ref:
        a, b = (_sem_parenteses(x) for x in r["contrast"].split(" - "))
        p = por_par[frozenset((a, b))]
        s = 1 if (p.a, p.b) == (a, b) else -1
        assert s * p.diferenca == pytest.approx(r[chave_est], **EXATO), r["contrast"]
        if com_ic:
            li, ls = (p.li, p.ls) if s == 1 else (-p.ls, -p.li)
            assert li == pytest.approx(r["li"], **tol_ic) and ls == pytest.approx(r["ls"], **tol_ic), r["contrast"]
        assert p.p == pytest.approx(r["p"], **tol_p), r["contrast"]


def cv_expdes(linhas):
    """CV impresso pelo ExpDes.pt ("CV = 5.02 %"), com duas casas."""
    return float(next(ln for ln in linhas if ln.startswith("CV =")).split()[2])


def compartilham(letras):
    return {frozenset((a, b)) for a, b in combinations(letras, 2) if set(letras[a]) & set(letras[b])}


# ----------------------------------------------------------------------------- fatorial em DBC

def test_r_fatorial_dbc_anova_e_desdobramento():
    ref = R["fatorial_dbc"]
    res = ag.fatorial(ler("fatorial_dbc.csv"), "ms_parte_aerea", ["formulacao", "regime"], bloco="bloco")
    for fonte, r in linhas_r(ref["anova"]).items():
        ln = res.linha(RESIDUO if fonte == "Residuals" else fonte)
        assert ln.gl == r["gl"] and ln.sq == pytest.approx(r["sq"], **EXATO), fonte
        if "f" in r:
            assert ln.f == pytest.approx(r["f"], **EXATO) and ln.p == pytest.approx(r["p"], **EXATO), fonte
    assert round(res.cv(), 2) == cv_expdes(ref["expdes"])
    d = res.dados
    for fator, dentro, chave in [("formulacao", "regime", "tukey_formulacao_dentro_regime"),
                                 ("regime", "formulacao", "tukey_regime_dentro_formulacao")]:
        for nivel in d[dentro].unique():
            tm = ag.medias(res, fator, dados=d[d[dentro] == nivel])
            ref_n = [r for r in ref[chave] if r[dentro] == nivel]
            assert tm.epd == pytest.approx(ref_n[0]["SE"], **EXATO)
            conferir_pares(cp.tukey(tm).pares, ref_n)
    tm = ag.medias(res, "formulacao")
    for r in ref["medias_formulacao"]:
        i = tm.niveis.index(r["formulacao"])
        assert tm.medias[i] == pytest.approx(r["emmean"], **EXATO) and tm.ep == pytest.approx(r["SE"], **EXATO)


# ----------------------------------------------------------------------------- Dunnett (multcomp::glht)

def test_r_dunnett_glht():
    ref = R["dunnett_dbc"]
    res = ag.dbc(ler("dunnett_dbc.csv"), "ms_g", "tratamento", "bloco")
    tm = ag.medias(res, "tratamento")
    comp = cp.dunnett(tm, "Testemunha")
    # o p e o valor crítico do mvtnorm vêm de integração quase-Monte Carlo (erro ~1e-5)
    assert cp.dunnett_critico(3, tm.gl) == pytest.approx(ref["valor_critico"], abs=5e-4)
    assert tm.epd == pytest.approx(ref["ep"][0], **EXATO)
    pares = {p.a if p.b == "Testemunha" else p.b: p for p in comp.pares}
    for nome, est, li, ls, p in zip(ref["contraste"], ref["estimativa"], ref["li"], ref["ls"], ref["p"]):
        trat = nome.split(" - ")[0]
        par = pares[trat]
        s = 1 if par.a == trat else -1
        assert s * par.diferenca == pytest.approx(est, **EXATO)
        lo, hi = (par.li, par.ls) if s == 1 else (-par.ls, -par.li)
        assert lo == pytest.approx(li, abs=2e-3) and hi == pytest.approx(ls, abs=2e-3)
        assert par.p == pytest.approx(p, abs=2e-4)


# ----------------------------------------------------------------------------- ANCOVA (car::Anova tipo II + emmeans)

def test_r_ancova():
    ref = R["ancova_dbc"]
    res = ag.ancova.ancova(ler("ancova_dbc.csv"), "ms_g", ["formulacao"], "altura_inicial_cm", bloco="bloco")
    tab = {ln["fonte"].replace(" (covariável)", ""): ln for ln in res.tabela}
    for fonte, r in linhas_r(ref["anova_tipo2"]).items():
        ln = tab[RESIDUO if fonte == "Residuals" else fonte]
        assert ln["gl"] == r["gl"] and ln["sq"] == pytest.approx(r["sq"], **EXATO), fonte
        if "f" in r:
            assert ln["f"] == pytest.approx(r["f"], **EXATO) and ln["p"] == pytest.approx(r["p"], **EXATO), fonte
    assert res.coef_cov == pytest.approx(ref["coef_covariavel"], **EXATO)
    assert res.ep_cov == pytest.approx(ref["ep_covariavel"], **EXATO)
    assert res.qm_res == pytest.approx(ref["qm_residuo"], **EXATO) and res.gl_res == ref["gl_residuo"]
    assert res.qm_sem_covariavel == pytest.approx(ref["qm_residuo_sem_covariavel"], **EXATO)
    assert res.paralelismo_p == pytest.approx(ref["paralelismo_p"], **EXATO)
    assert res.trat_na_covariavel_p == pytest.approx(ref["tratamento_na_covariavel_p"], **EXATO)
    ma = ag.ancova.medias_ajustadas(res, "formulacao")
    for r in ref["medias_ajustadas"]:
        i = ma.niveis.index(r["formulacao"])
        assert ma.medias[i] == pytest.approx(r["emmean"], **EXATO) and ma.ep[i] == pytest.approx(r["SE"], **EXATO)
    conferir_pares(ma.pares, ref["tukey"], tol_p=dict(abs=1e-6))


# ----------------------------------------------------------------------------- regressão na ANOVA e dose ótima

def test_r_doses_decomposicao_e_dose_otima():
    ref = R["doses_dbc"]
    res = ag.dbc(ler("doses_dbc.csv"), "ms_g", "dose_mL_L", "bloco")
    rg = regressao_polinomial(res, "dose_mL_L")
    nossos = {ln["fonte"]: ln for ln in rg.decomposicao}
    for fonte_r, fonte in [("x", "Linear"), ("I(x^2)", "Quadrático"), ("I(x^3)", "Cúbico"),
                           ("dosef", "Desvios da regressão")]:
        r = linhas_r(ref["decomposicao"])[fonte_r]
        ln = nossos[fonte]
        assert ln["gl"] == r["gl"] and ln["sq"] == pytest.approx(r["sq"], **EXATO), fonte
        assert ln["f"] == pytest.approx(r["f"], **EXATO) and ln["p"] == pytest.approx(r["p"], **EXATO), fonte
    q = rg.modelos[2]
    assert list(q.coef) == pytest.approx([ref["coef_quadratico"][k] for k in ("b0", "b1", "b2")], **EXATO)
    faixa = (float(rg.niveis_x.min()), float(rg.niveis_x.max()))
    for chave, razao in [("met", 0.0), ("mee", 0.8 / 2.5)]:
        po = ponto_otimo(q, faixa, razao_precos=razao)
        assert po.x == pytest.approx(ref[chave]["x"], **EXATO), chave                 # car::deltaMethod
        assert po.li == pytest.approx(ref[chave]["li"], **EXATO) and po.ls == pytest.approx(ref[chave]["ls"], **EXATO)


# ----------------------------------------------------------------------------- GLM binomial

def test_r_glm_binomial():
    ref = R["germinacao"]
    r = glm.glm_tratamentos(ler("germinacao.csv"), "substrato", "binomial", sucessos="germinadas",
                            total="semeadas", bloco="bloco")
    assert r.desvio == pytest.approx(ref["desvio"], rel=1e-8) and r.gl_residuo == ref["gl_residuo"]
    assert r.dispersao == pytest.approx(ref["dispersao_pearson"], rel=1e-8)
    assert r.teste["estatistica"] == pytest.approx(ref["lr_substrato"]["estatistica"], rel=1e-8)
    assert r.teste["gl"] == ref["lr_substrato"]["gl"]
    assert r.teste["p"] == pytest.approx(ref["lr_substrato"]["p"], rel=1e-6)
    for x in ref["prob"]:
        i = r.niveis.index(x["substrato"])
        assert r.estimativas[i] == pytest.approx(x["prob"], **GLM_R)
        assert r.li[i] == pytest.approx(x["li"], **GLM_R) and r.ls[i] == pytest.approx(x["ls"], **GLM_R)
    por_par = {frozenset((p["a"], p["b"])): p for p in r.pares}
    for x in ref["pares_logito"]:
        a, b = (_sem_parenteses(s) for s in x["contrast"].split(" - "))
        p = por_par[frozenset((a, b))]
        s = 1 if (p["a"], p["b"]) == (a, b) else -1
        assert s * np.log(p["razao"]) == pytest.approx(x["estimate"], **GLM_R), x["contrast"]
        assert p["p"] == pytest.approx(x["p"], **GLM_P), x["contrast"]


# ----------------------------------------------------------------------------- Scott-Knott

def _grupos_scottknott(linhas):
    letras = {}
    for ln in linhas[2:]:
        partes = ln.split()
        letras[partes[0]] = "".join(partes[2:])
    return letras


def _grupos_expdes(linhas):
    i = next(k for k, ln in enumerate(linhas) if "Grupos Tratamentos" in ln)
    letras = {}
    for ln in linhas[i + 1:]:
        partes = ln.split()
        if len(partes) != 4:
            break
        letras[partes[2]] = partes[1]
    return letras


def test_r_scott_knott():
    ref = R["scott_knott"]
    d = pd.DataFrame(ref["dados"])
    res = ag.dbc(d, "y", "trat", "bloco")
    for fonte, r in linhas_r(ref["anova"]).items():
        assert res.linha(RESIDUO if fonte == "Residuals" else fonte).sq == pytest.approx(r["sq"], **EXATO)
    assert round(res.cv(), 2) == cv_expdes(ref["expdes"])
    nossas = cp.scott_knott(ag.medias(res, "trat")).letras
    sk = _grupos_scottknott(ref["scottknott"])
    ed = _grupos_expdes(ref["expdes"])
    assert len(sk) == len(ed) == 8
    assert compartilham(nossas) == compartilham(sk) == compartilham(ed)


# ----------------------------------------------------------------------------- curvas não lineares

def test_r_log_logistico4_drc():
    ref = R["ll4"]
    d = pd.DataFrame(ref["dados"])
    aj = log_logistico4(d["dose"], d["y"], ed=(10, 50, 90))
    assert aj.gl == ref["gl"]
    # O optim do drc para antes: a SQ residual dele é maior que a do agrostat. Por isso os parâmetros são comparados
    # em unidades de erro-padrão (diferença < 1% do EP, irrelevante para qualquer conclusão). Erros-padrão pela
    # Hessiana observada nos dois (no drc, por diferença finita): 1e-3.
    sq = lambda q: float(np.sum((d["y"] - aj.funcao(d["dose"].to_numpy(), *q)) ** 2))  # noqa: E731
    nossos = [aj.parametros[k] for k in "bcde"]
    assert sq(nossos) <= sq([ref["parametros"][k] for k in "bcde"])
    for k, v in ref["parametros"].items():
        assert aj.parametros[k] == pytest.approx(v, abs=0.01 * ref["ep"][k]), k
        assert aj.ep[k] == pytest.approx(ref["ep"][k], rel=1e-3), k
    for x in ref["ed"]:
        e = aj.derivados[f"ED{x['p']:g}"]
        assert e["valor"] == pytest.approx(x["estimativa"], abs=0.01 * x["ep"])
        assert e["ep"] == pytest.approx(x["ep"], rel=1e-3)
        assert e["li"] == pytest.approx(x["li"], rel=1e-3) and e["ls"] == pytest.approx(x["ls"], rel=1e-3)


def test_r_linear_plato_nls():
    ref = R["linear_plato"]
    d = pd.DataFrame(ref["dados"])
    aj = linear_plato(d["x"], d["y"])
    assert aj.gl == ref["gl"]
    assert aj.rmse == pytest.approx(ref["rmse"], rel=1e-6)
    for k, v in ref["parametros"].items():
        assert aj.parametros[k] == pytest.approx(v, rel=1e-6), k
        assert aj.ep[k] == pytest.approx(ref["ep"][k], rel=1e-4), k


# ----------------------------------------------------------------------------- parcelas perdidas (lm + car + emmeans + multcomp)

@pytest.mark.skipif("perdida_dbc" not in R, reason="gabarito do R ainda sem o bloco de parcelas perdidas: rode gerar_referencias.R")
def test_r_dbc_parcelas_perdidas():
    from agrostat import desbalanceado as db
    ref = R["perdida_dbc"]
    res = db.dbc_perdida(ler("perdida_dbc.csv"), "ms_g", "tratamento", "bloco")
    for fonte, r in linhas_r(ref["anova_tipo2"]).items():
        ln = res.linha("Resíduo" if fonte == "Residuals" else fonte)
        assert ln["gl"] == r["gl"] and ln["sq"] == pytest.approx(r["sq"], **EXATO), fonte
        if r.get("f") is not None:
            assert ln["f"] == pytest.approx(r["f"], **EXATO) and ln["p"] == pytest.approx(r["p"], **EXATO), fonte
    for r in ref["medias_ajustadas"]:
        i = res.niveis.index(r["tratamento"])
        assert res.medias[i] == pytest.approx(r["emmean"], **EXATO) and res.ep[i] == pytest.approx(r["SE"], **EXATO)
    conferir_pares(db.tukey_kramer(res).pares, ref["tukey"], tol_p=dict(abs=1e-6))
    comp, _ = db.dunnett_perdida(res, "Testemunha")
    pares = {p.a: p for p in comp.pares}
    for nome, est, li, ls, p in zip(*(ref["dunnett"][k] for k in ("contraste", "estimativa", "li", "ls", "p"))):
        par = pares[nome.split(" - ")[0]]
        assert par.diferenca == pytest.approx(est, **EXATO)
        assert par.li == pytest.approx(li, abs=2e-3) and par.ls == pytest.approx(ls, abs=2e-3)
        assert par.p == pytest.approx(p, abs=5e-4)
