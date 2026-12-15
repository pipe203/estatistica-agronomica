"""DIC e DBC com parcelas perdidas (um fator de tratamento).

Planta morta é a regra em vaso e em campo. Em vez de recusar, ajusta o modelo por mínimos quadrados:
- SQ de tratamento ajustada para blocos e SQ de bloco ajustada para tratamentos (tipo II, como `car::Anova`);
- médias ajustadas como no `emmeans` (média das predições sobre os blocos), com EP e covariâncias exatas;
- Tukey-Kramer (cada par com seu EP; quantil da amplitude estudentizada);
- Dunnett com correlações desiguais entre os contrastes (t multivariada, como `multcomp::glht`);
- incremento em relação ao controle com IC de Fieller que usa as variâncias e a covariância das médias ajustadas.

Níveis sem nenhuma observação (todas as plantas mortas) saem da análise com alerta.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .ancova import MediasAjustadas
from .comparacoes import Incremento, Par, ResultadoComparacao, letras_cld
from .nucleo import DadosInvalidos, checar_colunas, ordem_niveis

_MAXPTS = 400_000   # pontos da integração quase-Monte Carlo da t multivariada (erro ~1e-5 no p)


@dataclass
class ResultadoPerdida:
    resposta: str
    tratamento: str
    bloco: Optional[str]
    dados: pd.DataFrame                 # só as unidades observadas
    niveis: list[str]
    n: dict
    linhas: list[dict]                  # fonte, gl, sq, qm, f, p
    qm: float
    gl: int
    medias: np.ndarray                  # médias ajustadas
    medias_brutas: np.ndarray
    cov: np.ndarray                     # covariância das médias ajustadas
    residuos: np.ndarray
    ajustados: np.ndarray
    X: np.ndarray
    perdidas: int                       # células tratamento × bloco sem dado
    excluidos: list[str] = field(default_factory=list)
    alertas: list[str] = field(default_factory=list)
    delineamento: str = ""

    @property
    def ep(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def media_geral(self) -> float:
        return float(self.dados[self.resposta].mean())

    @property
    def cv(self) -> float:
        return float(100 * np.sqrt(self.qm) / self.media_geral)

    def linha(self, fonte: str) -> dict:
        return next(x for x in self.linhas if x["fonte"] == fonte)

    def cov_dif(self, i: int, j: int) -> float:
        return float(self.cov[i, i] + self.cov[j, j] - 2 * self.cov[i, j])


def _dummies(d: pd.DataFrame, fator: str, niveis: list[str]) -> np.ndarray:
    return np.column_stack([(d[fator] == v).to_numpy(float) for v in niveis[1:]]) if len(niveis) > 1 \
        else np.zeros((len(d), 0))


def _sqe(X: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return float(r @ r), len(y) - int(np.linalg.matrix_rank(X))


def dbc_perdida(df: pd.DataFrame, resposta: str, tratamento: str, bloco: Optional[str] = None,
                alfa: float = 0.05) -> ResultadoPerdida:
    """DBC (com `bloco`) ou DIC (sem) com parcelas perdidas. Aceita linhas com resposta vazia ou ausentes."""
    cols = [resposta, tratamento] + ([bloco] if bloco else [])
    checar_colunas(df, cols)
    d0 = df[cols].copy()
    d0[resposta] = pd.to_numeric(d0[resposta], errors="coerce")
    for f in cols[1:]:
        if d0[f].isna().any():
            raise DadosInvalidos(f"O fator '{f}' tem valores faltantes.")
        d0[f] = d0[f].astype(str)
    todos = ordem_niveis(d0[tratamento])
    d = d0.dropna(subset=[resposta]).reset_index(drop=True)
    n = d.groupby(tratamento).size().to_dict()
    excluidos = [v for v in todos if n.get(v, 0) == 0]
    niveis = [v for v in todos if n.get(v, 0) > 0]
    alertas = []
    if excluidos:
        alertas.append(f"Sem nenhuma observação (saíram da análise): {', '.join(excluidos)}.")
    um = [v for v in niveis if n[v] < 2]
    if um:
        alertas.append(f"Com uma só observação: {', '.join(um)}. A média desses níveis não tem repetição própria.")
    y = d[resposta].to_numpy(float)
    blocos = ordem_niveis(d[bloco]) if bloco else []
    Xt = _dummies(d, tratamento, niveis)
    Xb = _dummies(d, bloco, blocos) if bloco else np.zeros((len(d), 0))
    um_col = np.ones((len(d), 1))
    X = np.hstack([um_col, Xb, Xt])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise DadosInvalidos("O delineamento ficou desconexo depois das perdas (algum tratamento só aparece em "
                             "blocos sem os demais). Use o modelo misto com bloco aleatório (agrostat.script_r).")
    sqe, gl = _sqe(X, y)
    if gl < 1:
        raise DadosInvalidos("Sem graus de liberdade para o resíduo.")
    qm = sqe / gl
    linhas = []
    if bloco:
        sq_b = _sqe(np.hstack([um_col, Xt]), y)[0] - sqe
        glb = len(blocos) - 1
        linhas.append(dict(fonte=bloco, gl=glb, sq=sq_b, qm=sq_b / glb, f=sq_b / glb / qm,
                           p=float(stats.f.sf(sq_b / glb / qm, glb, gl))))
    sq_t = _sqe(np.hstack([um_col, Xb]), y)[0] - sqe
    glt = len(niveis) - 1
    linhas.append(dict(fonte=tratamento, gl=glt, sq=sq_t, qm=sq_t / glt, f=sq_t / glt / qm,
                       p=float(stats.f.sf(sq_t / glt / qm, glt, gl))))
    linhas.append(dict(fonte="Resíduo", gl=gl, sq=sqe, qm=qm, f=None, p=None))
    linhas.append(dict(fonte="Total", gl=len(y) - 1, sq=float(((y - y.mean()) ** 2).sum()), qm=None, f=None, p=None))
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    L = np.zeros((len(niveis), X.shape[1]))
    L[:, 0] = 1
    if bloco:
        L[:, 1:1 + len(blocos) - 1] = 1 / len(blocos)
    for i in range(1, len(niveis)):
        L[i, len(blocos) - 1 + i if bloco else i] = 1
    medias = L @ b
    cov = qm * L @ XtXi @ L.T
    if bloco:
        esperado = len(blocos) * len(todos)
        perdidas = esperado - len(d)
    else:
        perdidas = int(d0[resposta].isna().sum())
    brutas = np.array([d.loc[d[tratamento] == v, resposta].mean() for v in niveis])
    return ResultadoPerdida(resposta, tratamento, bloco, d, niveis, {v: int(n[v]) for v in niveis}, linhas, qm, gl,
                            medias, brutas, cov, y - X @ b, X @ b, X, int(perdidas), excluidos, alertas,
                            f"{'DBC' if bloco else 'DIC'} com parcelas perdidas")


# ----------------------------------------------------------------------------- comparações

def tukey_kramer(res: ResultadoPerdida, alfa: float = 0.05) -> ResultadoComparacao:
    k = len(res.niveis)
    q = float(stats.studentized_range.ppf(1 - alfa, k, res.gl))
    pares, dif = [], set()
    for i, j in combinations(range(k), 2):
        d = float(res.medias[i] - res.medias[j])
        se = np.sqrt(res.cov_dif(i, j))
        p = float(stats.studentized_range.sf(abs(d) / se * np.sqrt(2), k, res.gl))
        pares.append(Par(res.niveis[i], res.niveis[j], d, d - q / np.sqrt(2) * se, d + q / np.sqrt(2) * se, p))
        if p < alfa:
            dif.add(frozenset((res.niveis[i], res.niveis[j])))
    letras = letras_cld(res.niveis, res.medias, dif)
    return ResultadoComparacao("Tukey-Kramer", res.niveis, res.medias, letras, pares, None, alfa, "Resíduo",
                               res.gl, float(np.mean(res.ep)))


def _t_multivariada(R: np.ndarray, gl: float):
    """P(max |T_i| <= c) para T ~ t multivariada com correlação R. Até 8 contrastes: integração quase-Monte Carlo
    (erro ~1e-5); acima disso (ex.: 38 tratamentos contra o controle), simulação com 1 milhão de sorteios e semente
    fixa (erro-padrão do p ~2e-4 em p = 0,05), muito mais rápida em dimensão alta."""
    if len(R) <= 8:
        mv = stats.multivariate_t(shape=R, df=gl, allow_singular=True)

        def prob_max(c: float) -> float:
            lim = np.full(len(R), c)
            return float(mv.cdf(lim, lower_limit=-lim, maxpts=_MAXPTS, random_state=20261128))
        return prob_max
    rng = np.random.default_rng(20261128)
    Lc = np.linalg.cholesky(R + 1e-12 * np.eye(len(R)))
    maxs = np.concatenate([np.abs((rng.standard_normal((200_000, len(R))) @ Lc.T)
                                  / np.sqrt(rng.chisquare(gl, 200_000) / gl)[:, None]).max(1) for _ in range(5)])
    maxs.sort()
    return lambda c: float(np.searchsorted(maxs, c, side="right") / len(maxs))


def dunnett_perdida(res: ResultadoPerdida, controle: str, alfa: float = 0.05):
    """Dunnett exato para contrastes com correlações desiguais. Retorna (ResultadoComparacao, crítico)."""
    if controle not in res.niveis:
        raise DadosInvalidos(f"Controle '{controle}' sem observações ou ausente.")
    c = res.niveis.index(controle)
    outros = [i for i in range(len(res.niveis)) if i != c]
    C = np.zeros((len(outros), len(res.niveis)))
    for r, i in enumerate(outros):
        C[r, i], C[r, c] = 1, -1
    V = C @ res.cov @ C.T
    se = np.sqrt(np.diag(V))
    R = V / np.outer(se, se)
    prob_max = _t_multivariada(R, res.gl) if len(outros) > 1 else \
        (lambda x: float(1 - 2 * stats.t.sf(x, res.gl)))
    crit = float(optimize.brentq(lambda x: prob_max(x) - (1 - alfa), 0.5, 20, xtol=1e-6))
    pares = []
    for r, i in enumerate(outros):
        d = float(res.medias[i] - res.medias[c])
        t = abs(d) / se[r]
        p = max(0.0, 1 - prob_max(t))
        pares.append(Par(res.niveis[i], controle, d, d - crit * se[r], d + crit * se[r], p))
    letras = {v: "" for v in res.niveis}
    return ResultadoComparacao("Dunnett", res.niveis, res.medias, letras, pares, None, alfa, "Resíduo", res.gl,
                               float(np.mean(se))), crit


def incremento_perdida(res: ResultadoPerdida, controle: str, alfa: float = 0.05) -> list[Incremento]:
    """Variação % em relação ao controle com IC de Fieller (variâncias e covariância das médias ajustadas) e o
    crítico de Dunnett das correlações reais: exclui 0% exatamente quando o Dunnett é significativo."""
    comp, q = dunnett_perdida(res, controle, alfa)
    c = res.niveis.index(controle)
    mc, vc = float(res.medias[c]), float(res.cov[c, c])
    out = []
    for par in comp.pares:
        i = res.niveis.index(par.a)
        mt, vt, ct = float(res.medias[i]), float(res.cov[i, i]), float(res.cov[i, c])
        a, b, cc = mc ** 2 - q ** 2 * vc, -2 * (mt * mc - q ** 2 * ct), mt ** 2 - q ** 2 * vt
        if a <= 0:
            li, ls = -np.inf, np.inf
        else:
            raiz = np.sqrt(b * b - 4 * a * cc)
            li, ls = (-b - raiz) / (2 * a), (-b + raiz) / (2 * a)
        out.append(Incremento(par.a, 100 * (mt / mc - 1), 100 * (li - 1), 100 * (ls - 1), par.p, alfa))
    return out


def como_medias_ajustadas(res: ResultadoPerdida, comp: ResultadoComparacao) -> MediasAjustadas:
    """Adapta para o gráfico de médias ajustadas do motor."""
    epd = float(np.mean([np.sqrt(res.cov_dif(i, j)) for i, j in combinations(range(len(res.niveis)), 2)]))
    return MediasAjustadas(res.tratamento, res.niveis, res.medias, res.medias_brutas, res.ep, res.gl, comp.pares,
                           comp.letras, epd)
