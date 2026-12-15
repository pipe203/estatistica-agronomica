"""Fatores quantitativos: regressão polinomial dentro da ANOVA, doses ótimas, linear-platô e log-logística."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .anova import ResultadoAnova, TabelaMedias, medias


@dataclass
class ModeloPolinomial:
    grau: int
    coef: np.ndarray          # b0, b1, b2, ...
    cov: np.ndarray
    r2: float                 # R² sobre as médias (SQ regressão / SQ do fator)
    p_termo: float            # p do termo de maior grau
    p_falta_ajuste: Optional[float]
    gl_erro: float

    def prever(self, x):
        x = np.asarray(x, dtype=float)
        return sum(c * x ** i for i, c in enumerate(self.coef))

    def equacao(self, casas: int = 4) -> str:
        from .nucleo import fmt
        partes = [fmt(self.coef[0], casas)]
        for i, c in enumerate(self.coef[1:], start=1):
            sinal = "+" if c >= 0 else "−"
            termo = "x" if i == 1 else f"x{'²' if i == 2 else '³'}"
            partes.append(f"{sinal} {fmt(abs(c), casas)}{termo}")
        return "ŷ = " + " ".join(partes)


@dataclass
class ResultadoRegressao:
    fator: str
    niveis_x: np.ndarray
    medias: np.ndarray
    n: int
    decomposicao: list[dict]   # linhas: Linear, Quadrático, Cúbico, Desvios da regressão
    modelos: dict[int, ModeloPolinomial]
    grau_recomendado: Optional[int]
    justificativa: str
    tabela_medias: TabelaMedias
    extras: dict = field(default_factory=dict)


def _vander(x, grau):
    return np.vander(np.asarray(x, dtype=float), grau + 1, increasing=True)


def regressao_polinomial(res: ResultadoAnova, fator: str, grau_max: int = 3, alfa: float = 0.05,
                         dados: Optional[pd.DataFrame] = None, tm: Optional[TabelaMedias] = None) -> ResultadoRegressao:
    """Decompõe a SQ de um fator quantitativo em efeitos polinomiais, testados com o erro do fator.

    Use `tm` para regressão dentro de um nível de outro fator (desdobramento).
    """
    tm = tm or medias(res, fator, dados)
    x = np.array([float(v.replace(",", ".")) for v in tm.niveis])
    y = tm.medias
    k = len(x)
    grau_max = min(grau_max, k - 1, 3)
    n = tm.n
    sq_fator = n * float(np.sum((y - y.mean()) ** 2))
    decomp, modelos = [], {}
    sq_ant = 0.0
    for g in range(1, grau_max + 1):
        V = _vander(x, g)
        coef, *_ = np.linalg.lstsq(V, y, rcond=None)
        sq_reg = n * float(np.sum((V @ coef - y.mean()) ** 2))
        inc = sq_reg - sq_ant
        f = inc / tm.qm
        p = float(stats.f.sf(f, 1, tm.gl))
        gl_desv = k - 1 - g
        if gl_desv > 0:
            sq_desv = sq_fator - sq_reg
            f_d = (sq_desv / gl_desv) / tm.qm
            p_d = float(stats.f.sf(f_d, gl_desv, tm.gl))
        else:
            p_d = None
        cov = tm.qm * np.linalg.inv(n * V.T @ V)
        modelos[g] = ModeloPolinomial(g, coef, cov, sq_reg / sq_fator if sq_fator > 0 else np.nan, p, p_d, tm.gl)
        nome = {1: "Linear", 2: "Quadrático", 3: "Cúbico"}[g]
        decomp.append({"fonte": nome, "gl": 1, "sq": inc, "qm": inc, "f": f, "p": p})
        sq_ant = sq_reg
    gl_desv = k - 1 - grau_max
    if gl_desv > 0:
        sq_desv = sq_fator - sq_ant
        f_d = (sq_desv / gl_desv) / tm.qm
        decomp.append({"fonte": "Desvios da regressão", "gl": gl_desv, "sq": sq_desv, "qm": sq_desv / gl_desv,
                       "f": f_d, "p": float(stats.f.sf(f_d, gl_desv, tm.gl))})

    # recomendação: maior grau com termo significativo e falta de ajuste não significativa
    grau_rec, motivo = None, "Nenhum termo polinomial significativo: relate a média geral e o IC; não force curva."
    for g in sorted(modelos, reverse=True):
        mdl = modelos[g]
        if mdl.p_termo < alfa and (mdl.p_falta_ajuste is None or mdl.p_falta_ajuste >= alfa):
            grau_rec = g
            motivo = (f"Grau {g}: termo de maior grau significativo (p = {mdl.p_termo:.3f}) e falta de ajuste "
                      + ("não testável (sem GL)" if mdl.p_falta_ajuste is None else f"não significativa (p = {mdl.p_falta_ajuste:.3f})")
                      + ". Confirme a plausibilidade biológica antes de adotar.")
            break
    if grau_rec is None and any(m.p_termo < alfa for m in modelos.values()):
        motivo = ("Há termo significativo, mas a falta de ajuste também é significativa: o polinômio não descreve "
                  "bem a resposta. Considere linear-platô, Mitscherlich ou log-logística.")
    if grau_rec == 3:
        motivo += " Polinômio cúbico raramente tem interpretação biológica; prefira modelo não linear se fizer sentido."
    return ResultadoRegressao(fator, x, y, n, decomp, modelos, grau_rec, motivo, tm)


@dataclass
class PontoOtimo:
    x: float
    y: float
    li: float
    ls: float
    dentro_da_faixa: bool
    tipo: str


def ponto_otimo(mdl: ModeloPolinomial, faixa: tuple[float, float], razao_precos: float = 0.0,
                alfa: float = 0.05) -> Optional[PontoOtimo]:
    """Quadrático: dose de máxima eficiência técnica (razao_precos = 0) ou econômica (Px/Py).

    x* = (Px/Py − b1) / (2·b2); IC pelo método delta.
    """
    if mdl.grau != 2:
        return None
    b0, b1, b2 = mdl.coef
    if b2 == 0:
        return None
    x = (razao_precos - b1) / (2 * b2)
    grad = np.array([0.0, -1 / (2 * b2), -(razao_precos - b1) / (2 * b2 ** 2)])
    ep = float(np.sqrt(grad @ mdl.cov @ grad))
    t = stats.t.ppf(1 - alfa / 2, mdl.gl_erro)
    tipo = "máximo" if b2 < 0 else "mínimo"
    tipo = ("dose de máxima eficiência econômica" if razao_precos else f"ponto de {tipo} (máxima eficiência técnica)")
    return PontoOtimo(float(x), float(mdl.prever(x)), x - t * ep, x + t * ep, faixa[0] <= x <= faixa[1], tipo)


# ----------------------------------------------------------------------------- modelos não lineares

@dataclass
class AjusteNaoLinear:
    modelo: str
    parametros: dict[str, float]
    ep: dict[str, float]
    ic: dict[str, tuple[float, float]]
    rmse: float
    gl: int
    funcao: object
    derivados: dict = field(default_factory=dict)

    def prever(self, x):
        return self.funcao(np.asarray(x, dtype=float), *self.parametros.values())


def _ic(par, cov, nomes, gl, alfa):
    ep = np.sqrt(np.diag(cov))
    t = stats.t.ppf(1 - alfa / 2, gl)
    return ({n: float(e) for n, e in zip(nomes, ep)},
            {n: (float(p - t * e), float(p + t * e)) for n, p, e in zip(nomes, par, ep)})


def _cov_hessiana_observada(f, x, y, par, gl):
    """Covariância pela Hessiana observada da soma de quadrados dos resíduos, V = 2·s²·H⁻¹ (como o drc).

    Difere da aproximação de Gauss-Newton (J'J, usada pelo nls) pelo termo de curvatura Σ rᵢ·∇²fᵢ; com
    resíduos grandes a diferença chega a alguns por cento nos erros-padrão.
    """
    par = np.asarray(par, float)
    k = len(par)
    h = 1e-4 * np.maximum(np.abs(par), 1e-2)

    def sq(q):
        return float(np.sum((y - f(x, *q)) ** 2))

    H = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = h[i], h[j]
            H[i, j] = H[j, i] = (sq(par + ei + ej) - sq(par + ei - ej) - sq(par - ei + ej)
                                 + sq(par - ei - ej)) / (4 * h[i] * h[j])
    V = 2 * (sq(par) / gl) * np.linalg.inv(H)
    if not np.all(np.isfinite(V)) or np.any(np.diag(V) <= 0):
        raise np.linalg.LinAlgError("Hessiana não positiva definida")
    return V


def linear_plato(x, y, alfa: float = 0.05) -> AjusteNaoLinear:
    """y = a + b·min(x, x0). Retorna a dose crítica x0 (junção) com IC assintótico."""
    x, y = np.asarray(x, float), np.asarray(y, float)

    def f(x, a, b, x0):
        return a + b * np.minimum(x, x0)

    ordem = np.sort(np.unique(x))
    p0 = [y[x == ordem[0]].mean(), (y.max() - y.min()) / (np.median(ordem) - ordem[0] + 1e-9), np.median(ordem)]
    par, cov = optimize.curve_fit(f, x, y, p0=p0, maxfev=20000)
    gl = len(y) - 3
    rmse = float(np.sqrt(np.sum((y - f(x, *par)) ** 2) / gl))
    nomes = ["a", "b", "x0"]
    ep, ic = _ic(par, cov, nomes, gl, alfa)
    return AjusteNaoLinear("Linear-platô", dict(zip(nomes, map(float, par))), ep, ic, rmse, gl, f,
                           {"plato": float(par[0] + par[1] * par[2])})


def log_logistico4(x, y, alfa: float = 0.05, ed: tuple[float, ...] = (50.0,)) -> AjusteNaoLinear:
    """Log-logístico de 4 parâmetros (parametrização LL.4 do pacote drc):

    f(x) = c + (d − c) / (1 + exp(b·(ln x − ln e))); e = ED50. Doses zero são aceitas.
    Retorna EDp (p% da redução entre d e c) com IC pelo método delta. Erros-padrão pela Hessiana observada,
    como o drc (validado contra drc 4.0); se ela não for positiva definida, cai para Gauss-Newton.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)

    def f(x, b, c, d, e):
        with np.errstate(divide="ignore", over="ignore"):
            z = np.where(x > 0, np.exp(b * (np.log(np.where(x > 0, x, 1.0)) - np.log(e))), 0.0)
        return c + (d - c) / (1 + z)

    pos = x[x > 0]
    p0 = [1.0, y.min(), y.max(), float(np.median(pos))]
    limites = ([-np.inf, -np.inf, -np.inf, 1e-12], [np.inf, np.inf, np.inf, np.inf])
    par, cov = optimize.curve_fit(f, x, y, p0=p0, bounds=limites, maxfev=50000)
    gl = len(y) - 4
    try:
        cov = _cov_hessiana_observada(f, x, y, par, gl)
    except np.linalg.LinAlgError:
        pass
    rmse = float(np.sqrt(np.sum((y - f(x, *par)) ** 2) / gl))
    nomes = ["b", "c", "d", "e"]
    ep, ic = _ic(par, cov, nomes, gl, alfa)
    b, c, d, e = par
    t = stats.t.ppf(1 - alfa / 2, gl)
    eds = {}
    for p in ed:
        r = p / (100 - p)
        val = e * r ** (1 / b)
        g = np.zeros(4)
        g[0] = -val * np.log(r) / b ** 2
        g[3] = r ** (1 / b)
        se = float(np.sqrt(g @ cov @ g))
        eds[f"ED{p:g}"] = {"valor": float(val), "ep": se, "li": float(val - t * se), "ls": float(val + t * se)}
    return AjusteNaoLinear("Log-logístico 4p (LL.4)", dict(zip(nomes, map(float, par))), ep, ic, rmse, gl, f, eds)
