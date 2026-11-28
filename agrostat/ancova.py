"""Análise de covariância (ANCOVA) com uma covariável medida antes dos tratamentos.

Exemplos: altura ou massa inicial da muda, número de folhas na aplicação, estande inicial.
Ajustar pela covariável remove variação que não é do tratamento e aumenta a precisão.

- Delineamentos: DIC ou DBC, com 1 ou 2 fatores de tratamento (dados balanceados nos fatores).
- Somas de quadrados tipo II (a covariável quebra a ortogonalidade; cada efeito é ajustado
  para a covariável e para os efeitos que não o contêm).
- Médias ajustadas no valor médio da covariável, ponderando igualmente os níveis dos demais
  fatores e blocos (como emmeans), com Tukey-Kramer para os pares.
- Checagens: paralelismo das retas (covariável × tratamento) e efeito do tratamento sobre a
  própria covariável (sinal de que ela foi medida depois da aplicação).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, product
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .comparacoes import Par, letras_cld
from .nucleo import DadosInvalidos, checar_balanceamento, checar_colunas, ordem_niveis


@dataclass
class MediasAjustadas:
    fator: str
    niveis: list[str]
    medias: np.ndarray          # ajustadas
    medias_brutas: np.ndarray
    ep: np.ndarray
    gl: float
    pares: list[Par]
    letras: dict[str, str]
    epd_medio: float
    contexto: str = ""


@dataclass
class ResultadoAncova:
    resposta: str
    covariavel: str
    fatores: list[str]
    bloco: Optional[str]
    tabela: list[dict]
    coef_cov: float
    ep_cov: float
    p_cov: float
    paralelismo_p: Optional[float]
    trat_na_covariavel_p: float
    qm_res: float
    gl_res: int
    qm_sem_covariavel: float
    media_geral: float
    media_cov: float
    medias: dict[str, MediasAjustadas]
    residuos: np.ndarray
    ajustados: np.ndarray
    X: np.ndarray
    dados: pd.DataFrame
    alertas: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def reducao_variancia(self) -> float:
        """Redução relativa do QM do resíduo obtida com a covariável (0–1)."""
        return 1 - self.qm_res / self.qm_sem_covariavel

    def cv(self) -> float:
        return 100 * np.sqrt(self.qm_res) / self.media_geral


class _Desenho:
    """Matriz de modelo de posto completo (codificação de tratamento) para termos fatoriais + covariável."""

    def __init__(self, d: pd.DataFrame, fatores: Sequence[str]):
        self.niveis = {f: ordem_niveis(d[f]) for f in fatores}

    def colunas(self, d: pd.DataFrame, termo: str) -> np.ndarray:
        partes = []
        for f in termo.split(":"):
            nv = self.niveis[f]
            partes.append(np.column_stack([(d[f].astype(str) == v).to_numpy(float) for v in nv[1:]]))
        M = partes[0]
        for P in partes[1:]:
            M = np.einsum("ni,nj->nij", M, P).reshape(len(d), -1)
        return M

    def matriz(self, d: pd.DataFrame, termos: Sequence[str], cov: Optional[np.ndarray] = None,
               extra: Optional[np.ndarray] = None) -> np.ndarray:
        blocos = [np.ones((len(d), 1))] + [self.colunas(d, t) for t in termos]
        if cov is not None:
            blocos.append(np.asarray(cov, float)[:, None])
        if extra is not None:
            blocos.append(extra)
        return np.hstack(blocos)


def _rss(y, X):
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    return float(r @ r), int(rank), coef, X @ coef


def _contem(maior: str, menor: str) -> bool:
    a, b = set(maior.split(":")), set(menor.split(":"))
    return b < a


def ancova(df: pd.DataFrame, resposta: str, fatores: Sequence[str], covariavel: str, bloco: Optional[str] = None,
           alfa: float = 0.05) -> ResultadoAncova:
    fatores = list(fatores)
    if len(fatores) not in (1, 2):
        raise DadosInvalidos("ANCOVA deste motor aceita 1 ou 2 fatores de tratamento.")
    cols = [resposta, covariavel, *fatores] + ([bloco] if bloco else [])
    checar_colunas(df, cols)
    d = df[cols].copy()
    for c in (resposta, covariavel):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if d[[resposta, covariavel]].isna().any().any():
        raise DadosInvalidos("Resposta e covariável precisam ser numéricas e completas.")
    for f in fatores + ([bloco] if bloco else []):
        d[f] = d[f].astype(str)
    d = d.reset_index(drop=True)
    checar_balanceamento(d, fatores)
    y = d[resposta].to_numpy(float)
    x = d[covariavel].to_numpy(float)
    xc = x - x.mean()
    todos = ([bloco] if bloco else []) + fatores
    des = _Desenho(d, todos)
    termos_trat = list(fatores) + ([f"{fatores[0]}:{fatores[1]}"] if len(fatores) == 2 else [])
    termos = ([bloco] if bloco else []) + termos_trat

    X = des.matriz(d, termos, xc)
    rss_c, rank_c, coef, ajust = _rss(y, X)
    gl_res = len(y) - rank_c
    qm_res = rss_c / gl_res

    tabela = []
    # covariável ajustada para todos os termos
    X_sem = des.matriz(d, termos)
    rss_s, rank_s, _, _ = _rss(y, X_sem)
    sq_cov = rss_s - rss_c
    f_cov = sq_cov / qm_res
    if bloco:
        Xb = des.matriz(d, [t for t in termos if t != bloco], xc)
        rb, kb, _, _ = _rss(y, Xb)
        tabela.append(_linha(bloco, rank_c - kb, rb - rss_c, qm_res, gl_res))
    tabela.append(_linha(f"{covariavel} (covariável)", 1, sq_cov, qm_res, gl_res))
    for t in termos_trat:
        base = [u for u in termos if u != t and not _contem(u, t)]
        X0 = des.matriz(d, base, xc)
        X1 = des.matriz(d, base + [t], xc)
        r0, k0, _, _ = _rss(y, X0)
        r1, k1, _, _ = _rss(y, X1)
        tabela.append(_linha(t, k1 - k0, r0 - r1, qm_res, gl_res))
    tabela.append({"fonte": "Resíduo", "gl": gl_res, "sq": rss_c, "qm": qm_res, "f": None, "p": None})

    cov_coef = qm_res * np.linalg.pinv(X.T @ X)
    b = float(coef[-1])
    ep_b = float(np.sqrt(cov_coef[-1, -1]))
    p_b = float(2 * stats.t.sf(abs(b / ep_b), gl_res))

    # paralelismo: covariável × células de tratamento
    celulas = d[fatores].agg("|".join, axis=1)
    niveis_cel = list(dict.fromkeys(celulas))
    inter = np.column_stack([(celulas == c).to_numpy(float) * xc for c in niveis_cel[1:]])
    X_par = des.matriz(d, termos, xc, inter)
    r_par, k_par, _, _ = _rss(y, X_par)
    gl_par = k_par - rank_c
    p_par = None
    if gl_par > 0 and len(y) - k_par > 0:
        f_par = ((rss_c - r_par) / gl_par) / (r_par / (len(y) - k_par))
        p_par = float(stats.f.sf(f_par, gl_par, len(y) - k_par))

    # tratamento afetando a covariável (indício de covariável medida depois)
    Xx0 = des.matriz(d, [bloco] if bloco else [])
    Xx1 = des.matriz(d, termos)
    rx0, kx0, _, _ = _rss(x, Xx0)
    rx1, kx1, _, _ = _rss(x, Xx1)
    glx = len(x) - kx1
    p_trat_x = float(stats.f.sf(((rx0 - rx1) / (kx1 - kx0)) / (rx1 / glx), kx1 - kx0, glx)) if glx > 0 and rx1 > 0 else 1.0

    res = ResultadoAncova(resposta, covariavel, fatores, bloco, tabela, b, ep_b, p_b, p_par, p_trat_x, qm_res,
                          gl_res, rss_s / (len(y) - rank_s), float(y.mean()), float(x.mean()), {}, y - ajust,
                          ajust, X, d)
    res.info.update({"des": des, "coef": coef, "cov_coef": cov_coef, "termos": termos})

    for f in fatores:
        res.medias[f] = medias_ajustadas(res, f, alfa=alfa)
    if p_par is not None and p_par < alfa:
        res.alertas.append("As retas da covariável não são paralelas entre os tratamentos (interação covariável × "
                           "tratamento significativa): o efeito do tratamento depende do valor inicial. Relate por faixa "
                           "da covariável ou use o modelo com interação (script R).")
    if p_trat_x < alfa:
        res.alertas.append("A covariável difere entre tratamentos. Se ela foi medida depois da aplicação, ela absorve "
                           "parte do efeito do tratamento e a ANCOVA fica enviesada: use só covariáveis medidas antes.")
    if p_b >= alfa:
        res.alertas.append("A covariável não explicou variação relevante da resposta: a ANCOVA não trouxe ganho; a ANOVA "
                           "sem covariável é suficiente (decisão deve ser a planejada, não a de menor p).")
    return res


def _linha(fonte, gl, sq, qm_res, gl_res):
    qm = sq / gl if gl else np.nan
    f = qm / qm_res
    return {"fonte": fonte, "gl": gl, "sq": sq, "qm": qm, "f": f, "p": float(stats.f.sf(f, gl, gl_res))}


def _grade(res: ResultadoAncova, fixos: dict) -> pd.DataFrame:
    """Todas as combinações de blocos e fatores, com os níveis em `fixos` presos."""
    des = res.info["des"]
    nomes = ([res.bloco] if res.bloco else []) + res.fatores
    listas = [[fixos[n]] if n in fixos else des.niveis[n] for n in nomes]
    return pd.DataFrame(list(product(*listas)), columns=nomes)


def medias_ajustadas(res: ResultadoAncova, fator: str, dentro: Optional[dict] = None,
                     alfa: float = 0.05) -> MediasAjustadas:
    """Médias de `fator` ajustadas para a covariável (no valor médio), opcionalmente dentro de um nível
    de outro fator (ex.: dentro={'regime': 'Déficit'}), com Tukey-Kramer."""
    des = res.info["des"]
    coef, V = res.info["coef"], res.info["cov_coef"]
    dentro = dentro or {}
    niveis = des.niveis[fator]
    L = []
    for nv in niveis:
        g = _grade(res, {**dentro, fator: nv})
        Xg = des.matriz(g, res.info["termos"], np.zeros(len(g)))
        L.append(Xg.mean(axis=0))
    L = np.array(L)
    m = L @ coef
    ep = np.sqrt(np.einsum("ij,jk,ik->i", L, V, L))
    d = res.dados
    filtro = np.ones(len(d), bool)
    for k, v in dentro.items():
        filtro &= (d[k] == v).to_numpy()
    brutas = np.array([d.loc[filtro & (d[fator] == nv).to_numpy(), res.resposta].mean() for nv in niveis])
    k = len(niveis)
    pares, dif, epds = [], set(), []
    qcrit = stats.studentized_range.ppf(1 - alfa, k, res.gl_res) / np.sqrt(2)
    for i, j in combinations(range(k), 2):
        c = L[j] - L[i]
        dlt = float(c @ coef)
        se = float(np.sqrt(c @ V @ c))
        epds.append(se)
        p = float(stats.studentized_range.sf(abs(dlt) / se * np.sqrt(2), k, res.gl_res))
        pares.append(Par(niveis[j], niveis[i], dlt, dlt - qcrit * se, dlt + qcrit * se, p))
        if p < alfa:
            dif.add(frozenset((niveis[i], niveis[j])))
    ctx = ", ".join(f"{a} = {b}" for a, b in dentro.items())
    return MediasAjustadas(fator, niveis, m, brutas, ep, res.gl_res, pares, letras_cld(niveis, m, dif),
                           float(np.mean(epds)) if epds else float("nan"), ctx)
