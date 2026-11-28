"""Funções básicas: checagem de dados, formatação brasileira de números e utilidades."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


class DadosInvalidos(ValueError):
    """Dados incompatíveis com a análise pedida (faltantes, desbalanceamento, coluna ausente)."""


def checar_colunas(df: pd.DataFrame, colunas: Iterable[str]) -> None:
    faltando = [c for c in colunas if c not in df.columns]
    if faltando:
        raise DadosInvalidos(f"Colunas ausentes nos dados: {faltando}. Colunas disponíveis: {list(df.columns)}")


def preparar(df: pd.DataFrame, resposta: str, fatores: Sequence[str]) -> pd.DataFrame:
    """Copia os dados, converte fatores em texto e a resposta em número, e recusa faltantes."""
    checar_colunas(df, [resposta, *fatores])
    d = df[[resposta, *fatores]].copy()
    d[resposta] = pd.to_numeric(d[resposta], errors="coerce")
    if d[resposta].isna().any():
        linhas = d.index[d[resposta].isna()].tolist()
        raise DadosInvalidos(
            f"A resposta '{resposta}' tem valores faltantes ou não numéricos nas linhas {linhas[:10]}. "
            "Análise clássica exige dados completos: corrija os dados ou use o modelo misto (agrostat.script_r)."
        )
    for f in fatores:
        if d[f].isna().any():
            raise DadosInvalidos(f"O fator '{f}' tem valores faltantes.")
        d[f] = d[f].astype(str)
    return d


def checar_balanceamento(d: pd.DataFrame, fatores: Sequence[str]) -> int:
    """Exige o mesmo número de observações em todas as combinações dos fatores. Retorna esse número."""
    contagem = d.groupby(list(fatores), observed=True).size()
    niveis = [d[f].nunique() for f in fatores]
    esperado = int(np.prod(niveis))
    if len(contagem) != esperado or contagem.nunique() != 1:
        raise DadosInvalidos(
            "Dados desbalanceados ou com combinações ausentes para "
            f"{list(fatores)} (combinações presentes: {len(contagem)} de {esperado}; "
            f"contagens: {sorted(set(contagem.tolist()))}). A ANOVA clássica deste motor só aceita dados "
            "balanceados. Use o modelo misto em R: agrostat.script_r.gerar_script_r(...)."
        )
    return int(contagem.iloc[0])


def ordem_niveis(serie: pd.Series) -> list[str]:
    """Ordena níveis numericamente quando possível (doses), senão na ordem de aparição."""
    unicos = list(dict.fromkeys(serie.astype(str)))
    try:
        return sorted(unicos, key=lambda v: float(v.replace(",", ".")))
    except ValueError:
        return unicos


# ----------------------------------------------------------------------------- formatação

def fmt(x: float, casas: int = 2) -> str:
    """Número com vírgula decimal e ponto de milhar (padrão brasileiro)."""
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    s = f"{x:,.{casas}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_p(p: float) -> str:
    """p-valor exato com três casas; abaixo de 0,001 vira '< 0,001'."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "—"
    if p < 0.001:
        return "< 0,001"
    return fmt(p, 3)


def p_txt(p: float) -> str:
    """'p < 0,001' ou 'p = 0,034' — pronto para entrar numa frase."""
    f = fmt_p(p)
    return f"p {f}" if f.startswith("<") else f"p = {f}"


def casas_sugeridas(valores: Sequence[float]) -> int:
    """Casas decimais coerentes com a magnitude dos dados (2–3 algarismos significativos na média)."""
    m = float(np.nanmedian(np.abs(np.asarray(valores, dtype=float))))
    if m == 0 or math.isnan(m):
        return 2
    if m >= 1000:
        return 0
    if m >= 100:
        return 1
    if m >= 1:
        return 2
    return max(2, int(-math.floor(math.log10(m))) + 2)


def tabela_markdown(linhas: list[list[str]], cabecalho: list[str]) -> str:
    out = ["| " + " | ".join(cabecalho) + " |", "|" + "|".join("---" for _ in cabecalho) + "|"]
    for linha in linhas:
        out.append("| " + " | ".join(str(c) for c in linha) + " |")
    return "\n".join(out)
