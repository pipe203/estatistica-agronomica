"""ANOVA para delineamentos balanceados, com o termo de erro correto para cada efeito.

Motor único: somas de quadrados sequenciais por projeção (mínimos quadrados). Em dados
balanceados e com termos em ordem de marginalidade, SQ sequencial = tipos II e III.
Cada delineamento declara os termos e qual erro testa cada um.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .nucleo import DadosInvalidos, checar_balanceamento, ordem_niveis, preparar

RESIDUO = "Resíduo"


# ----------------------------------------------------------------------------- núcleo

def _indicadora(d: pd.DataFrame, fatores: Sequence[str]) -> np.ndarray:
    rotulo = d[list(fatores)].astype(str).agg("|".join, axis=1)
    return pd.get_dummies(rotulo).to_numpy(dtype=float)


def _ajuste(y: np.ndarray, X: np.ndarray) -> tuple[float, int, np.ndarray]:
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    ajustado = X @ coef
    rss = float(np.sum((y - ajustado) ** 2))
    return rss, int(rank), ajustado


@dataclass
class Linha:
    fonte: str
    gl: float
    sq: float
    qm: float
    f: Optional[float] = None
    p: Optional[float] = None
    erro: Optional[str] = None


@dataclass
class ResultadoAnova:
    delineamento: str
    resposta: str
    linhas: list[Linha]
    residuos: np.ndarray
    ajustados: np.ndarray
    dados: pd.DataFrame
    media_geral: float
    erros: dict[str, tuple[float, float]]  # nome -> (QM, GL)
    fatores_trat: list[str]
    blocagem: list[str]
    repeticoes: int
    info: dict = field(default_factory=dict)

    def linha(self, fonte: str) -> Linha:
        for ln in self.linhas:
            if ln.fonte == fonte:
                return ln
        raise KeyError(fonte)

    def cv(self, erro: str = RESIDUO) -> float:
        qm, _ = self.erros[erro]
        return 100.0 * np.sqrt(qm) / self.media_geral

    def como_tabela(self) -> pd.DataFrame:
        return pd.DataFrame([ln.__dict__ for ln in self.linhas])


def anova_balanceada(
    df: pd.DataFrame,
    resposta: str,
    termos: Sequence[str],
    erros: Optional[dict[str, str]] = None,
    nomes_erro: Optional[dict[str, str]] = None,
    delineamento: str = "",
    fatores_trat: Sequence[str] = (),
    blocagem: Sequence[str] = (),
) -> ResultadoAnova:
    """ANOVA sequencial.

    termos: na ordem de marginalidade, ex. ["bloco", "A", "bloco:A", "B", "A:B"].
    erros: termo -> termo usado como erro (padrão: Resíduo).
    nomes_erro: termo -> nome de exibição quando o termo é um estrato de erro (ex. "Erro a").
    """
    erros = dict(erros or {})
    nomes_erro = dict(nomes_erro or {})
    fatores = sorted({f for t in termos for f in t.split(":")})
    d = preparar(df, resposta, fatores)
    y = d[resposta].to_numpy(dtype=float)
    n = len(y)
    X = np.ones((n, 1))
    rss_ant, rank_ant, _ = _ajuste(y, X)
    brutas: list[tuple[str, int, float]] = []
    for t in termos:
        X = np.hstack([X, _indicadora(d, t.split(":"))])
        rss, rank, _ = _ajuste(y, X)
        brutas.append((t, rank - rank_ant, rss_ant - rss))
        rss_ant, rank_ant = rss, rank
    rss_final, rank_final, ajustados = _ajuste(y, X)
    gl_res = n - rank_final

    estratos: dict[str, tuple[float, float]] = {}
    for t, gl, sq in brutas:
        if t in nomes_erro:
            estratos[t] = (sq / gl if gl else np.nan, gl)
    if gl_res > 0:
        estratos[RESIDUO] = (rss_final / gl_res, gl_res)

    linhas: list[Linha] = []
    for t, gl, sq in brutas:
        qm = sq / gl if gl else np.nan
        nome = nomes_erro.get(t, t)
        if t in nomes_erro:
            linhas.append(Linha(nome, gl, sq, qm))
            continue
        e = erros.get(t, RESIDUO)
        if e not in estratos:
            linhas.append(Linha(nome, gl, sq, qm))
            continue
        qme, gle = estratos[e]
        fval = qm / qme if qme > 0 else np.nan
        pval = float(stats.f.sf(fval, gl, gle)) if qme > 0 else np.nan
        linhas.append(Linha(nome, gl, sq, qm, fval, pval, nomes_erro.get(e, e)))
    if gl_res > 0:
        linhas.append(Linha(RESIDUO, gl_res, rss_final, rss_final / gl_res))
    linhas.append(Linha("Total", n - 1, float(np.sum((y - y.mean()) ** 2)), np.nan))

    erros_exib = {nomes_erro.get(k, k): v for k, v in estratos.items()}
    rep = checar_balanceamento(d, [*fatores_trat]) if fatores_trat else 1
    res = ResultadoAnova(
        delineamento=delineamento,
        resposta=resposta,
        linhas=linhas,
        residuos=y - ajustados,
        ajustados=ajustados,
        dados=d,
        media_geral=float(y.mean()),
        erros=erros_exib,
        fatores_trat=list(fatores_trat),
        blocagem=list(blocagem),
        repeticoes=rep,
    )
    res.info["X"] = X          # matriz do modelo completo (usada no envelope simulado e no lineup)
    return res


# ----------------------------------------------------------------------------- delineamentos

def dic(df, resposta, trat):
    """Delineamento inteiramente casualizado."""
    d = preparar(df, resposta, [trat])
    checar_balanceamento(d, [trat])
    return anova_balanceada(d, resposta, [trat], delineamento="DIC", fatores_trat=[trat])


def dbc(df, resposta, trat, bloco):
    """Blocos casualizados (uma parcela por tratamento em cada bloco)."""
    d = preparar(df, resposta, [trat, bloco])
    r = checar_balanceamento(d, [trat, bloco])
    if r != 1:
        raise DadosInvalidos(
            f"Há {r} observações por tratamento × bloco. Se forem subamostras da mesma parcela, "
            "tire a média por parcela antes (agrostat.nucleo) — subamostra não é repetição."
        )
    res = anova_balanceada(d, resposta, [bloco, trat], delineamento="DBC", fatores_trat=[trat], blocagem=[bloco])
    res.repeticoes = d[bloco].nunique()
    return res


def dql(df, resposta, trat, linha, coluna):
    """Quadrado latino."""
    d = preparar(df, resposta, [trat, linha, coluna])
    k = d[trat].nunique()
    if not (d[linha].nunique() == d[coluna].nunique() == k and len(d) == k * k):
        raise DadosInvalidos("Quadrado latino exige k tratamentos, k linhas, k colunas e k² parcelas.")
    res = anova_balanceada(d, resposta, [linha, coluna, trat], delineamento="DQL",
                           fatores_trat=[trat], blocagem=[linha, coluna])
    res.repeticoes = k
    return res


def fatorial(df, resposta, fatores: Sequence[str], bloco: Optional[str] = None):
    """Fatorial com 2 ou 3 fatores, em DIC (bloco=None) ou DBC."""
    fatores = list(fatores)
    if len(fatores) not in (2, 3):
        raise DadosInvalidos("Use 2 ou 3 fatores.")
    d = preparar(df, resposta, fatores + ([bloco] if bloco else []))
    r = checar_balanceamento(d, fatores)
    termos = list(fatores)
    if len(fatores) == 2:
        termos += [f"{fatores[0]}:{fatores[1]}"]
    else:
        a, b, c = fatores
        termos += [f"{a}:{b}", f"{a}:{c}", f"{b}:{c}", f"{a}:{b}:{c}"]
    if bloco:
        termos = [bloco] + termos
    res = anova_balanceada(d, resposta, termos, delineamento=f"Fatorial em {'DBC' if bloco else 'DIC'}",
                           fatores_trat=fatores, blocagem=[bloco] if bloco else [])
    res.repeticoes = r
    return res


def fatorial_adicional(df, resposta, a: str, b: str, rotulo_adicional: str, bloco: Optional[str] = None):
    """Fatorial A×B + um tratamento adicional (testemunha fora do fatorial).

    Nas linhas do tratamento adicional, as colunas `a` e `b` devem conter `rotulo_adicional`.
    Decompõe os GL de tratamento em: Fatorial vs. Adicional (1 GL), A, B e A×B, todos testados
    contra o resíduo da análise completa.
    """
    d = preparar(df, resposta, [a, b] + ([bloco] if bloco else []))
    d["_trat"] = d[a] + " × " + d[b]
    ad = (d[a] == rotulo_adicional) & (d[b] == rotulo_adicional)
    if not ad.any():
        raise DadosInvalidos(f"Nenhuma linha com '{rotulo_adicional}' nas colunas {a} e {b}.")
    checar_balanceamento(d, ["_trat"])
    termos = ([bloco] if bloco else []) + ["_trat"]
    completo = anova_balanceada(d, resposta, termos, delineamento="", fatores_trat=["_trat"])
    qme, gle = completo.erros[RESIDUO]
    sq_trat = completo.linha("_trat").sq
    gl_trat = completo.linha("_trat").gl
    fat = d.loc[~ad]
    termos_f = ([bloco] if bloco else []) + [a, b, f"{a}:{b}"]
    parcial = anova_balanceada(fat, resposta, termos_f, fatores_trat=[a, b])
    sq_a, sq_b, sq_ab = (parcial.linha(t).sq for t in (a, b, f"{a}:{b}"))
    gl_a, gl_b, gl_ab = (parcial.linha(t).gl for t in (a, b, f"{a}:{b}"))
    sq_ad = sq_trat - sq_a - sq_b - sq_ab

    def ln(nome, gl, sq):
        qm = sq / gl
        f = qm / qme
        return Linha(nome, gl, sq, qm, f, float(stats.f.sf(f, gl, gle)), RESIDUO)

    linhas = []
    if bloco:
        linhas.append(completo.linha(bloco))
    linhas += [
        ln("Tratamentos", gl_trat, sq_trat),
        ln(a, gl_a, sq_a),
        ln(b, gl_b, sq_b),
        ln(f"{a}:{b}", gl_ab, sq_ab),
        ln("Fatorial vs. Adicional", gl_trat - gl_a - gl_b - gl_ab, sq_ad),
        completo.linha(RESIDUO),
        completo.linha("Total"),
    ]
    completo.linhas = linhas
    completo.delineamento = f"Fatorial + adicional em {'DBC' if bloco else 'DIC'}"
    completo.fatores_trat = [a, b]
    completo.blocagem = [bloco] if bloco else []
    completo.repeticoes = checar_balanceamento(d, ["_trat"])
    completo.info["adicional"] = rotulo_adicional
    completo.info["dados_fatorial"] = fat
    completo.info["coluna_tratamento"] = "_trat"
    completo.dados = d
    return completo


def parcela_subdividida(df, resposta, parcela: str, subparcela: str, bloco: str, parcelas_em: str = "DBC"):
    """Parcela subdividida. `bloco` = bloco (DBC) ou identificador da repetição (DIC).

    A é testado contra o Erro a (bloco × A em DBC; repetição dentro de A em DIC);
    B e A×B contra o Erro b (resíduo).
    """
    d = preparar(df, resposta, [parcela, subparcela, bloco])
    checar_balanceamento(d, [parcela, subparcela])
    ea = f"{bloco}:{parcela}"
    if parcelas_em.upper() == "DBC":
        termos = [bloco, parcela, ea, subparcela, f"{parcela}:{subparcela}"]
        blocagem = [bloco]
        erros_sp = {parcela: ea, bloco: ea}   # bloco também fica no estrato das parcelas
    else:
        termos = [parcela, ea, subparcela, f"{parcela}:{subparcela}"]
        blocagem = []
        erros_sp = {parcela: ea}
    res = anova_balanceada(
        d, resposta, termos,
        erros=erros_sp,
        nomes_erro={ea: "Erro a"},
        delineamento=f"Parcela subdividida em {parcelas_em.upper()}",
        fatores_trat=[parcela, subparcela], blocagem=blocagem,
    )
    # renomeia o resíduo como Erro b
    qm_b = res.erros.pop(RESIDUO)
    res.erros["Erro b"] = qm_b
    for ln in res.linhas:
        if ln.fonte == RESIDUO:
            ln.fonte = "Erro b"
        if ln.erro == RESIDUO:
            ln.erro = "Erro b"
    res.repeticoes = d[bloco].nunique()
    res.info["parcela"] = parcela
    res.info["subparcela"] = subparcela
    return res


def faixas(df, resposta, a: str, b: str, bloco: str):
    """Parcelas em faixas (strip-plot) em blocos: três erros distintos."""
    d = preparar(df, resposta, [a, b, bloco])
    checar_balanceamento(d, [a, b])
    ea, eb = f"{bloco}:{a}", f"{bloco}:{b}"
    res = anova_balanceada(
        d, resposta, [bloco, a, ea, b, eb, f"{a}:{b}"],
        erros={a: ea, b: eb, bloco: "_sem_teste"},
        nomes_erro={ea: "Erro a", eb: "Erro b"},
        delineamento="Faixas em DBC", fatores_trat=[a, b], blocagem=[bloco],
    )
    qm_c = res.erros.pop(RESIDUO)
    res.erros["Erro c"] = qm_c
    for ln in res.linhas:
        if ln.fonte == RESIDUO:
            ln.fonte = "Erro c"
        if ln.erro == RESIDUO:
            ln.erro = "Erro c"
    res.repeticoes = d[bloco].nunique()
    return res


# ----------------------------------------------------------------------------- médias e erros

@dataclass
class TabelaMedias:
    niveis: list[str]
    medias: np.ndarray
    n: int              # observações por média
    qm: float           # QM do erro apropriado
    gl: float           # GL desse erro
    nome_erro: str

    @property
    def ep(self) -> float:
        return float(np.sqrt(self.qm / self.n))

    @property
    def epd(self) -> float:
        """Erro-padrão da diferença entre duas médias."""
        return float(np.sqrt(2 * self.qm / self.n))

    def ic(self, alfa: float = 0.05) -> np.ndarray:
        t = stats.t.ppf(1 - alfa / 2, self.gl)
        return np.column_stack([self.medias - t * self.ep, self.medias + t * self.ep])


def erro_de(res: ResultadoAnova, fator: str) -> tuple[str, float, float]:
    """Erro que testa o fator na ANOVA (nome, QM, GL)."""
    for ln in res.linhas:
        if ln.fonte == fator and ln.erro:
            qm, gl = res.erros[ln.erro]
            return ln.erro, qm, gl
    nome = RESIDUO if RESIDUO in res.erros else list(res.erros)[-1]
    qm, gl = res.erros[nome]
    return nome, qm, gl


def medias(res: ResultadoAnova, fator: str, dados: Optional[pd.DataFrame] = None) -> TabelaMedias:
    """Médias marginais de um fator, com o erro que o testa na ANOVA."""
    d = res.dados if dados is None else dados
    niveis = ordem_niveis(d[fator])
    g = d.groupby(fator)[res.resposta]
    m = np.array([g.get_group(nv).mean() for nv in niveis])
    n = int(g.size().iloc[0])
    nome, qm, gl = erro_de(res, fator)
    return TabelaMedias(niveis, m, n, qm, gl, nome)


def erro_combinado_subdividida(res: ResultadoAnova) -> tuple[float, float]:
    """QM e GL (Satterthwaite) para comparar níveis da parcela dentro de um nível da subparcela."""
    qa, ga = res.erros["Erro a"]
    qb, gb = res.erros["Erro b"]
    b = res.dados[res.info["subparcela"]].nunique()
    qc = (qa + (b - 1) * qb) / b
    glc = (qa + (b - 1) * qb) ** 2 / (qa ** 2 / ga + ((b - 1) * qb) ** 2 / gb)
    return qc, glc


def desdobramento(res: ResultadoAnova, fator: str, dentro_de: str) -> list[dict]:
    """Efeito de `fator` dentro de cada nível de `dentro_de` (para interação significativa)."""
    d = res.dados.copy()
    if "adicional" in res.info:
        d = res.info["dados_fatorial"]
    resp = res.resposta
    erro_nome, qm, gl = None, None, None
    if res.delineamento.startswith("Parcela subdividida") and fator == res.info.get("parcela"):
        qm, gl = erro_combinado_subdividida(res)
        erro_nome = "Erro combinado (Satterthwaite)"
    else:
        for ln in res.linhas:
            if ln.fonte in (f"{fator}:{dentro_de}", f"{dentro_de}:{fator}") and ln.erro:
                erro_nome = ln.erro
                qm, gl = res.erros[ln.erro]
        if qm is None:
            erro_nome, qm, gl = erro_de(res, fator)
    saida = []
    for nivel in ordem_niveis(d[dentro_de]):
        sub = d[d[dentro_de] == nivel]
        g = sub.groupby(fator)[resp]
        n_cel = int(g.size().iloc[0])
        sq = n_cel * float(np.sum((g.mean() - sub[resp].mean()) ** 2))
        glf = sub[fator].nunique() - 1
        f = (sq / glf) / qm
        saida.append({
            "fonte": f"{fator} d. {dentro_de} = {nivel}", "gl": glf, "sq": sq, "qm": sq / glf,
            "f": f, "p": float(stats.f.sf(f, glf, gl)), "erro": erro_nome, "qm_erro": qm, "gl_erro": gl,
            "nivel": nivel,
        })
    return saida
