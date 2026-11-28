"""Diagnóstico de pressupostos sobre os resíduos do modelo do delineamento."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import stats

from .anova import ResultadoAnova


@dataclass
class Diagnostico:
    shapiro_w: float
    shapiro_p: float
    levene_p: Optional[float]
    bartlett_p: Optional[float]
    nao_aditividade_p: Optional[float]
    residuos_extremos: list[dict]
    assimetria: float
    alertas: list[str] = field(default_factory=list)

    def resumo(self) -> str:
        from .nucleo import fmt, fmt_p
        partes = [f"Shapiro-Wilk nos resíduos: W = {fmt(self.shapiro_w, 3)}, p = {fmt_p(self.shapiro_p)}"]
        if self.levene_p is not None:
            partes.append(f"Levene (Brown-Forsythe): p = {fmt_p(self.levene_p)}")
        if self.bartlett_p is not None:
            partes.append(f"Bartlett: p = {fmt_p(self.bartlett_p)}")
        if self.nao_aditividade_p is not None:
            partes.append(f"Não aditividade de Tukey: p = {fmt_p(self.nao_aditividade_p)}")
        return "; ".join(partes) + "."


def diagnosticar(res: ResultadoAnova, alfa: float = 0.05) -> Diagnostico:
    r = res.residuos
    d = res.dados
    gl_res = list(res.erros.values())[-1][1]
    n = len(r)
    p_par = n - gl_res
    s = np.sqrt(np.sum(r ** 2) / gl_res) if gl_res > 0 else np.nan
    # resíduo padronizado aproximado (alavanca média p/n em delineamentos balanceados)
    rp = r / (s * np.sqrt(max(1 - p_par / n, 1e-9)))
    w, p_sw = stats.shapiro(r) if n >= 3 else (np.nan, np.nan)
    grupos_col = d[res.fatores_trat].astype(str).agg("|".join, axis=1)
    grupos = [r[grupos_col.to_numpy() == g] for g in dict.fromkeys(grupos_col)]
    lev = bart = None
    if all(len(g) >= 2 for g in grupos) and len(grupos) >= 2:
        lev = float(stats.levene(*grupos, center="median").pvalue)
        if all(np.var(g) > 0 for g in grupos):
            bart = float(stats.bartlett(*grupos).pvalue)
    nadd = None
    if res.delineamento == "DBC":
        nadd = _nao_aditividade(res)
    extremos = [
        {"linha": int(i), "residuo_padronizado": float(rp[i]),
         **{c: d.iloc[i][c] for c in res.fatores_trat + res.blocagem}}
        for i in np.where(np.abs(rp) > 3)[0]
    ]
    assim = float(stats.skew(r))
    alertas = []
    if p_sw < alfa:
        alertas.append("Resíduos se afastam da normalidade: veja o gráfico Q-Q antes de decidir; "
                       "se a variável é contagem/proporção, troque a distribuição (GLM) em vez de transformar.")
    if lev is not None and lev < alfa:
        alertas.append("Variâncias heterogêneas entre tratamentos: verifique se a variância cresce com a média "
                       "(log/Gama) ou modele a variância (script R com nlme::varIdent).")
    if nadd is not None and nadd < alfa:
        alertas.append("Indício de não aditividade bloco × tratamento: efeito multiplicativo? Teste a escala log.")
    if extremos:
        alertas.append(f"{len(extremos)} resíduo(s) padronizado(s) acima de |3|: confira digitação e causa física; "
                       "não exclua sem justificativa e relate análise com e sem o valor.")
    if p_par > 0 and gl_res < 10:
        alertas.append(f"Apenas {gl_res:g} GL no resíduo: testes de pressupostos e de médias têm pouco poder.")
    return Diagnostico(float(w), float(p_sw), lev, bart, nadd, extremos, assim, alertas)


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
