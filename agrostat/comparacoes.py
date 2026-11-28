"""Comparações de médias: Tukey, Dunnett, Scott-Knott, contrastes e letras (compact letter display)."""

from __future__ import annotations

import string
from dataclasses import dataclass
from itertools import combinations
from typing import Optional, Sequence

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy import integrate, optimize, stats

from .anova import TabelaMedias


# ----------------------------------------------------------------------------- letras

def letras_cld(niveis: Sequence[str], medias: Sequence[float], diferentes: set[frozenset]) -> dict[str, str]:
    """Letras pelo algoritmo inserir-absorver (Piepho, 2004). Maior média recebe 'a'.

    diferentes: pares de níveis com diferença significativa.
    """
    ordem = [niveis[i] for i in np.argsort(-np.asarray(medias), kind="stable")]
    colunas: list[set[str]] = [set(ordem)]
    for par in diferentes:
        i, j = tuple(par)
        novas = []
        for col in colunas:
            if i in col and j in col:
                novas.append(col - {i})
                novas.append(col - {j})
            else:
                novas.append(col)
        # absorver: remove colunas contidas em outras
        unicas = []
        for c in novas:
            if c and not any(c < o for o in novas) and c not in unicas:
                unicas.append(c)
        colunas = unicas
    colunas.sort(key=lambda c: min(ordem.index(x) for x in c))
    alfabeto = list(string.ascii_lowercase) + [a + b for a in string.ascii_lowercase for b in string.ascii_lowercase]
    letras = {nv: "" for nv in niveis}
    for k, col in enumerate(colunas):
        for nv in col:
            letras[nv] += alfabeto[k]
    return letras


# ----------------------------------------------------------------------------- Tukey

@dataclass
class Par:
    a: str
    b: str
    diferenca: float
    li: float
    ls: float
    p: float


@dataclass
class ResultadoComparacao:
    metodo: str
    niveis: list[str]
    medias: np.ndarray
    letras: dict[str, str]
    pares: list[Par]
    dms: Optional[float]
    alfa: float
    erro: str
    gl: float
    ep: float

    def significativos(self) -> list[Par]:
        return [p for p in self.pares if p.p < self.alfa]


def tukey(tm: TabelaMedias, alfa: float = 0.05) -> ResultadoComparacao:
    """Tukey HSD com médias de mesmo n (dados balanceados). IC e p ajustados como em TukeyHSD() do R."""
    k = len(tm.niveis)
    q = stats.studentized_range.ppf(1 - alfa, k, tm.gl)
    ep = tm.ep
    dms = q * ep
    pares, dif = [], set()
    for i, j in combinations(range(k), 2):
        d = tm.medias[j] - tm.medias[i]
        p = float(stats.studentized_range.sf(abs(d) / ep, k, tm.gl))
        pares.append(Par(tm.niveis[j], tm.niveis[i], d, d - dms, d + dms, p))
        if p < alfa:
            dif.add(frozenset((tm.niveis[i], tm.niveis[j])))
    letras = letras_cld(tm.niveis, tm.medias, dif)
    return ResultadoComparacao("Tukey", tm.niveis, tm.medias, letras, pares, dms, alfa, tm.nome_erro, tm.gl, ep)


# ----------------------------------------------------------------------------- Dunnett

_Z, _WZ = hermegauss(80)
_WZ = _WZ / np.sqrt(2 * np.pi)


def _prob_max_abs(d: float, m: int, gl: float, rho: float = 0.5) -> float:
    """P(max_i |T_i| <= d) para m t's com correlação comum rho e gl graus de liberdade."""
    sr, s1 = np.sqrt(rho), np.sqrt(1 - rho)

    def interno(s: float) -> float:
        a = stats.norm.cdf((d * s - sr * _Z) / s1) - stats.norm.cdf((-d * s - sr * _Z) / s1)
        return float(np.sum(_WZ * a ** m))

    if not np.isfinite(gl) or gl > 1e5:
        return interno(1.0)
    dist = stats.chi(gl, scale=1 / np.sqrt(gl))
    lo, hi = dist.ppf(1e-12), dist.ppf(1 - 1e-12)
    val, _ = integrate.quad(lambda s: dist.pdf(s) * interno(s), lo, hi, limit=200)
    return float(val)


def dunnett_critico(m: int, gl: float, alfa: float = 0.05) -> float:
    """Valor crítico bilateral de Dunnett para m comparações com o controle (n iguais)."""
    return float(optimize.brentq(lambda d: _prob_max_abs(d, m, gl) - (1 - alfa), 0.5, 20, xtol=1e-6))


def dunnett(tm: TabelaMedias, controle: str, alfa: float = 0.05) -> ResultadoComparacao:
    """Dunnett bilateral: cada tratamento contra o controle (dados balanceados)."""
    if controle not in tm.niveis:
        raise ValueError(f"Controle '{controle}' não está entre os níveis {tm.niveis}.")
    k = len(tm.niveis)
    m = k - 1
    epd = tm.epd
    crit = dunnett_critico(m, tm.gl, alfa)
    ic = tm.niveis.index(controle)
    pares = []
    for i, nv in enumerate(tm.niveis):
        if i == ic:
            continue
        d = tm.medias[i] - tm.medias[ic]
        tval = abs(d) / epd
        p = max(0.0, 1 - _prob_max_abs(tval, m, tm.gl))
        pares.append(Par(nv, controle, d, d - crit * epd, d + crit * epd, p))
    letras = {nv: "" for nv in tm.niveis}
    for p in pares:
        letras[p.a] = "*" if p.p < alfa else "ns"
    return ResultadoComparacao("Dunnett", tm.niveis, tm.medias, letras, pares, crit * epd, alfa,
                               tm.nome_erro, tm.gl, tm.ep)


# ----------------------------------------------------------------------------- Scott-Knott

def scott_knott(tm: TabelaMedias, alfa: float = 0.05) -> ResultadoComparacao:
    """Scott & Knott (1974): agrupamento sem sobreposição. Grupo de maior média = 'a'."""
    ordem = np.argsort(tm.medias)
    m_ord = tm.medias[ordem]
    s2y = tm.qm / tm.n
    nu = tm.gl
    grupos_finais: list[list[int]] = []

    def dividir(idx: list[int]) -> None:
        k = len(idx)
        if k < 2:
            grupos_finais.append(idx)
            return
        y = m_ord[idx]
        media = y.mean()
        melhor, corte = -1.0, None
        for c in range(1, k):
            g1, g2 = y[:c], y[c:]
            b0 = len(g1) * (g1.mean() - media) ** 2 + len(g2) * (g2.mean() - media) ** 2
            if b0 > melhor:
                melhor, corte = b0, c
        sigma0 = (np.sum((y - media) ** 2) + nu * s2y) / (k + nu)
        lam = (np.pi / (2 * (np.pi - 2))) * melhor / sigma0
        gl_l = k / (np.pi - 2)
        if lam > stats.chi2.ppf(1 - alfa, gl_l):
            dividir(idx[:corte])
            dividir(idx[corte:])
        else:
            grupos_finais.append(idx)

    dividir(list(range(len(m_ord))))
    grupos_finais.sort(key=lambda g: -m_ord[g].mean())
    letras = {}
    alfabeto = string.ascii_lowercase
    for k, g in enumerate(grupos_finais):
        for pos in g:
            letras[tm.niveis[ordem[pos]]] = alfabeto[k] if k < 26 else f"g{k + 1}"
    return ResultadoComparacao("Scott-Knott", tm.niveis, tm.medias, letras, [], None, alfa,
                               tm.nome_erro, tm.gl, tm.ep)


# ----------------------------------------------------------------------------- contrastes

@dataclass
class ResultadoContraste:
    nome: str
    coeficientes: dict[str, float]
    estimativa: float
    ep: float
    t: float
    p: float
    li: float
    ls: float
    gl: float


def contraste(tm: TabelaMedias, coeficientes: dict[str, float], nome: str = "", alfa: float = 0.05) -> ResultadoContraste:
    """Contraste linear entre médias (coeficientes somam zero)."""
    c = np.array([coeficientes.get(nv, 0.0) for nv in tm.niveis], dtype=float)
    if abs(c.sum()) > 1e-9:
        raise ValueError("Os coeficientes do contraste devem somar zero.")
    est = float(c @ tm.medias)
    ep = float(np.sqrt(tm.qm * np.sum(c ** 2) / tm.n))
    t = est / ep
    p = float(2 * stats.t.sf(abs(t), tm.gl))
    tc = stats.t.ppf(1 - alfa / 2, tm.gl)
    return ResultadoContraste(nome, coeficientes, est, ep, t, p, est - tc * ep, est + tc * ep, tm.gl)


def ortogonais(contrastes: Sequence[dict[str, float]]) -> bool:
    """Verdadeiro se todos os pares de contrastes forem ortogonais (n iguais)."""
    chaves = sorted({k for c in contrastes for k in c})
    vets = [np.array([c.get(k, 0.0) for k in chaves]) for c in contrastes]
    return all(abs(float(a @ b)) < 1e-9 for a, b in combinations(vets, 2))
