"""Diagnóstico dos pressupostos sobre os resíduos do modelo do delineamento.

Abordagem gráfica em primeiro lugar (Kozak & Piepho, 2018):
  - QQ-plot dos resíduos padronizados com envelope simulado (Atkinson, 1985);
  - resíduos vs. valores ajustados (homogeneidade e forma do modelo);
  - protocolo lineup: o gráfico real escondido entre gráficos simulados de um modelo correto.
Testes formais (Shapiro-Wilk, Levene/Brown-Forsythe, não aditividade de Tukey) ficam como
complemento, porque pré-testes alteram as taxas de erro da análise principal e respondem a uma
pergunta irrelevante (normalidade/homogeneidade exatas).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import stats

from .anova import ResultadoAnova


@dataclass
class Envelope:
    teoricos: np.ndarray
    observados: np.ndarray      # resíduos padronizados ordenados
    li: np.ndarray
    mediana: np.ndarray
    ls: np.ndarray
    fora: int
    n: int
    n_sim: int

    @property
    def limite_acaso(self) -> int:
        """Pontos fora que ainda são compatíveis com o acaso (5% esperados + 2 DP binomiais)."""
        return int(np.ceil(0.05 * self.n + 2 * np.sqrt(self.n * 0.05 * 0.95)))

    @property
    def adequado(self) -> bool:
        return self.fora <= self.limite_acaso


@dataclass
class Lineup:
    paineis: list            # [(ajustados, residuos), ...]
    posicao_real: int        # 1..n_paineis


@dataclass
class Diagnostico:
    envelope: Envelope
    funil_rho: float          # Spearman entre |resíduo| e valor ajustado
    funil_p: float
    shapiro_w: float
    shapiro_p: float
    levene_p: Optional[float]
    bartlett_p: Optional[float]
    nao_aditividade_p: Optional[float]
    residuos_extremos: list[dict]
    assimetria: float
    lineup: Optional[Lineup] = None
    residuos_padronizados: Optional[np.ndarray] = None
    ajustados: Optional[np.ndarray] = None
    alertas: list[str] = field(default_factory=list)

    def resumo_grafico(self) -> str:
        from .nucleo import fmt, fmt_p, p_txt  # noqa: F401
        e = self.envelope
        txt = (f"QQ-plot com envelope simulado de 95% ({e.n_sim} simulações): {e.fora} de {e.n} resíduos fora do "
               f"envelope (até {e.limite_acaso} é compatível com o acaso) → "
               + ("normalidade aproximada adequada" if e.adequado else "afastamento da normalidade a investigar") + ". ")
        txt += ("Resíduos vs. ajustados sem padrão de funil" if not (self.funil_p < 0.05 and self.funil_rho > 0) else
                "Resíduos vs. ajustados com indício de funil (variância cresce com a média)")
        txt += f" (Spearman |resíduo| × ajustado: ρ = {fmt(self.funil_rho, 2)}, {p_txt(self.funil_p)})."
        return txt

    def resumo_testes(self) -> str:
        from .nucleo import fmt, fmt_p, p_txt  # noqa: F401
        partes = [f"Shapiro-Wilk nos resíduos: W = {fmt(self.shapiro_w, 3)}, {p_txt(self.shapiro_p)}"]
        if self.levene_p is not None:
            partes.append(f"Levene (Brown-Forsythe): {p_txt(self.levene_p)}")
        if self.nao_aditividade_p is not None:
            partes.append(f"não aditividade de Tukey: {p_txt(self.nao_aditividade_p)}")
        return "; ".join(partes) + "."

    def resumo(self) -> str:   # compatibilidade com a versão 1.0
        return self.resumo_grafico() + " " + self.resumo_testes()


# ----------------------------------------------------------------------------- núcleo numérico

def _semente(*arrays) -> int:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.round(np.asarray(a, float), 10)).tobytes())
    return int.from_bytes(h.digest()[:4], "little")


def _projetor(X: np.ndarray) -> np.ndarray:
    return X @ np.linalg.pinv(X)


def residuos_padronizados(residuos: np.ndarray, X: np.ndarray, gl_res: float) -> np.ndarray:
    P = _projetor(X)
    h = np.clip(np.diag(P), 0, 1 - 1e-9)
    s = np.sqrt(np.sum(residuos ** 2) / gl_res)
    return residuos / (s * np.sqrt(1 - h))


def envelope_normal(residuos: np.ndarray, X: np.ndarray, gl_res: float, n_sim: int = 999,
                    nivel: float = 0.95, semente: Optional[int] = None) -> Envelope:
    """Envelope simulado de Atkinson (1985) para os resíduos padronizados de um modelo linear.

    Simula y* ~ N(0, 1) (os resíduos não dependem dos efeitos fixos), reajusta o mesmo modelo
    e guarda os quantis de cada estatística de ordem dos resíduos padronizados.
    """
    n = len(residuos)
    P = _projetor(X)
    M = np.eye(n) - P
    h = np.clip(np.diag(P), 0, 1 - 1e-9)
    rng = np.random.default_rng(semente if semente is not None else _semente(residuos))
    E = M @ rng.standard_normal((n, n_sim))
    S = np.sqrt(np.sum(E ** 2, axis=0) / gl_res)
    R = np.sort(E / (S[None, :] * np.sqrt(1 - h)[:, None]), axis=0)
    a = (1 - nivel) / 2
    li, med, ls = (np.quantile(R, q, axis=1) for q in (a, 0.5, 1 - a))
    obs = np.sort(residuos_padronizados(residuos, X, gl_res))
    teo = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    fora = int(np.sum((obs < li - 1e-12) | (obs > ls + 1e-12)))
    return Envelope(teo, obs, li, med, ls, fora, n, n_sim)


def lineup(residuos: np.ndarray, ajustados: np.ndarray, X: np.ndarray, gl_res: float,
           n_paineis: int = 20, semente: Optional[int] = None) -> Lineup:
    """Protocolo lineup: o gráfico real de resíduos vs. ajustados entre n−1 gráficos de dados
    simulados de um modelo correto (mesmos valores ajustados, erros normais com a mesma variância)."""
    n = len(residuos)
    P = _projetor(X)
    s = np.sqrt(np.sum(residuos ** 2) / gl_res)
    rng = np.random.default_rng(semente if semente is not None else _semente(residuos, ajustados) + 7)
    pos = int(rng.integers(1, n_paineis + 1))
    paineis = []
    for k in range(1, n_paineis + 1):
        if k == pos:
            paineis.append((np.asarray(ajustados, float), np.asarray(residuos, float)))
        else:
            y = ajustados + rng.normal(0, s, n)
            fit = P @ y
            paineis.append((fit, y - fit))
    return Lineup(paineis, pos)


# ----------------------------------------------------------------------------- diagnóstico completo

def diagnosticar_residuos(residuos, ajustados, X: np.ndarray, gl_res: float, grupos: Optional[np.ndarray] = None,
                          alfa: float = 0.05, n_sim: int = 999, com_lineup: bool = True,
                          rotulos: Optional[list[dict]] = None) -> Diagnostico:
    residuos = np.asarray(residuos, float)
    ajustados = np.asarray(ajustados, float)
    n = len(residuos)
    env = envelope_normal(residuos, X, gl_res, n_sim)
    rp = residuos_padronizados(residuos, X, gl_res)
    if np.ptp(ajustados) > 1e-12:
        rho, p_funil = stats.spearmanr(np.abs(residuos), ajustados)
    else:
        rho, p_funil = 0.0, 1.0
    w, p_sw = stats.shapiro(residuos) if n >= 3 else (np.nan, np.nan)
    lev = bart = None
    if grupos is not None:
        gs = [residuos[grupos == g] for g in dict.fromkeys(grupos)]
        if len(gs) >= 2 and all(len(g) >= 2 for g in gs):
            lev = float(stats.levene(*gs, center="median").pvalue)
            if all(np.var(g) > 0 for g in gs):
                bart = float(stats.bartlett(*gs).pvalue)
    extremos = [{"linha": int(i), "residuo_padronizado": float(rp[i]), **(rotulos[i] if rotulos else {})}
                for i in np.where(np.abs(rp) > 3)[0]]
    diag = Diagnostico(env, float(rho), float(p_funil), float(w), float(p_sw), lev, bart, None, extremos,
                       float(stats.skew(residuos)),
                       lineup(residuos, ajustados, X, gl_res) if com_lineup else None, rp, ajustados)
    if not env.adequado:
        diag.alertas.append(
            f"{env.fora} resíduos fora do envelope (o acaso explica até {env.limite_acaso}): veja onde se afastam no "
            "QQ-plot. Caudas pesadas ou assimetria em contagem/proporção pedem outra distribuição (GLM), não "
            "transformação às cegas.")
    if p_funil < alfa and rho > 0:
        diag.alertas.append("A dispersão dos resíduos cresce com o valor ajustado (funil): variância proporcional à "
                            "média. Considere escala log, GLM Gama ou modelar a variância (script R com nlme::varIdent).")
    if extremos:
        diag.alertas.append(f"{len(extremos)} resíduo(s) padronizado(s) acima de |3|: confira digitação e causa física; "
                            "não exclua sem justificativa e relate a análise com e sem o valor.")
    if gl_res < 10:
        diag.alertas.append(f"Apenas {gl_res:g} GL no resíduo: o diagnóstico e as comparações têm pouca sensibilidade.")
    return diag


def diagnosticar(res: ResultadoAnova, alfa: float = 0.05, n_sim: int = 999, com_lineup: bool = True) -> Diagnostico:
    d = res.dados
    gl_res = list(res.erros.values())[-1][1]
    grupos = d[res.fatores_trat].astype(str).agg("|".join, axis=1).to_numpy()
    rotulos = [{c: d.iloc[i][c] for c in res.fatores_trat + res.blocagem} for i in range(len(d))]
    diag = diagnosticar_residuos(res.residuos, res.ajustados, res.info["X"], gl_res, grupos, alfa, n_sim,
                                 com_lineup, rotulos)
    if res.delineamento == "DBC":
        diag.nao_aditividade_p = _nao_aditividade(res)
        if diag.nao_aditividade_p is not None and diag.nao_aditividade_p < alfa:
            diag.alertas.append("Indício de não aditividade bloco × tratamento: efeito multiplicativo? Teste a escala log.")
    return diag


def _nao_aditividade(res: ResultadoAnova) -> Optional[float]:
    d = res.dados
    trat, bloco = res.fatores_trat[0], res.blocagem[0]
    tab = d.pivot_table(index=trat, columns=bloco, values=res.resposta, aggfunc="mean")
    if tab.isna().any().any():
        return None
    y = tab.to_numpy()
    t, b = y.shape
    mg = y.mean()
    a = y.mean(axis=1) - mg
    be = y.mean(axis=0) - mg
    num = float(np.sum(y * np.outer(a, be))) ** 2
    den = float(np.sum(a ** 2) * np.sum(be ** 2))
    if den == 0:
        return None
    sq_na = num / den
    resid = y - mg - a[:, None] - be[None, :]
    sq_res = float(np.sum(resid ** 2))
    gl = (t - 1) * (b - 1) - 1
    if gl <= 0 or sq_res - sq_na <= 0:
        return None
    f = sq_na / ((sq_res - sq_na) / gl)
    return float(stats.f.sf(f, 1, gl))
