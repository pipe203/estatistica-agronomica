"""Blocos de relatório em português: tabelas, parágrafo de métodos e frases de resultado."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .nucleo import fmt, fmt_p, p_txt, tabela_markdown

PERFIS = {
    # o que muda conforme o destino do texto; "testes": relatar Shapiro/Levene como complemento do gráfico
    "tcc": {"tabela_anova": True, "asteriscos": False, "letras": True, "tendencia": False, "testes": True},
    "pab": {"tabela_anova": False, "asteriscos": False, "letras": True, "tendencia": False, "testes": True},
    "asa-cssa-sssa": {"tabela_anova": False, "asteriscos": True, "letras": True, "tendencia": False, "testes": False},
    "jas": {"tabela_anova": False, "asteriscos": False, "letras": True, "tendencia": True, "testes": False},
    "embrapa": {"tabela_anova": False, "asteriscos": False, "letras": True, "tendencia": False, "testes": False},
    "divulgacao": {"tabela_anova": False, "asteriscos": False, "letras": False, "tendencia": False, "testes": False},
}


def perfil(nome: str) -> dict:
    return PERFIS.get(nome, PERFIS["tcc"])


def asteriscos(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def tabela_anova_md(res, casas: int = 3, perfil: str = "tcc") -> str:
    usar_ast = PERFIS.get(perfil, PERFIS["tcc"])["asteriscos"]
    linhas = []
    for ln in res.linhas:
        p = "" if ln.p is None else (asteriscos(ln.p) if usar_ast else fmt_p(ln.p))
        f = "" if ln.f is None else fmt(ln.f, 2)
        qm = "" if ln.fonte == "Total" else fmt(ln.qm, casas)
        linhas.append([ln.fonte.replace("_trat", "Tratamentos"), fmt(ln.gl, 0), fmt(ln.sq, casas), qm, f, p,
                       ln.erro or ""])
    cab = ["Fonte de variação", "GL", "SQ", "QM", "F", "p" if not usar_ast else "Sig.", "Erro do teste"]
    cvs = "; ".join(f"CV ({k}) = {fmt(res.cv(k), 2)}%" for k in res.erros)
    return tabela_markdown(linhas, cab) + f"\n\n{cvs}. Média geral = {fmt(res.media_geral, casas)}."


def tabela_medias_md(tm, comp=None, casas: int = 2, unidade: str = "", titulo_fator: str = "Tratamento",
                     p_f: Optional[float] = None, cv: Optional[float] = None) -> str:
    linhas = []
    for i, nv in enumerate(tm.niveis):
        letra = f" {comp.letras.get(nv, '')}" if comp is not None else ""
        linhas.append([nv, f"{fmt(tm.medias[i], casas)} ± {fmt(tm.ep, casas)}{letra}"])
    if cv is not None:
        linhas.append(["**CV (%)**", fmt(cv, 1)])
    if p_f is not None:
        linhas.append(["**p (F)**", fmt_p(p_f)])
    cab = [titulo_fator, f"Média ± EP{(' (' + unidade + ')') if unidade else ''}"]
    nota = (f"Médias ± erro-padrão (n = {tm.n}; EP com {fmt(tm.gl, 1 if tm.gl % 1 else 0)} GL do {tm.nome_erro}). "
            f"Erro-padrão da diferença entre duas médias (EPD) = {fmt(tm.epd, casas)}.")
    if comp is not None and comp.metodo in ("Tukey", "Scott-Knott"):
        nota += f" Médias seguidas da mesma letra não diferem pelo teste de {comp.metodo} (α = {fmt(comp.alfa, 2)})."
    if comp is not None and comp.metodo == "Dunnett":
        nota += f" * difere da testemunha pelo teste de Dunnett (α = {fmt(comp.alfa, 2)}); ns: não difere."
    return tabela_markdown(linhas, cab) + "\n\n*" + nota + "*"


def frase_diferenca(a: str, b: str, dif: float, li: float, ls: float, media_ref: float, unidade: str,
                    p: float, casas: int = 2, estat: str = "", variavel: str = "a resposta",
                    contexto: str = "") -> str:
    """Frase de resultado com efeito em unidades + IC + % + p (padrão da skill)."""
    rel = 100 * dif / media_ref if media_ref else np.nan
    unidade = unidade.strip()
    u = f" {unidade}" if unidade else ""
    verbo = "aumentou" if dif > 0 else "reduziu"
    ctx = f", {contexto}," if contexto else ""
    if li <= 0 <= ls:
        lim = max(abs(li), abs(ls))
        return (f"Não foi detectada diferença em {variavel} entre {a} e {b}{ctx} (diferença: {fmt(dif, casas)}{u}; "
                f"IC95%: {fmt(li, casas)} a {fmt(ls, casas)}; {p_txt(p)}). O intervalo não exclui efeitos de até "
                f"{fmt(lim, casas)}{u} ({fmt(100 * lim / media_ref, 0)}% da média de {b}).").replace(",, ", ", ")
    return (f"{a} {verbo} {variavel} em {fmt(abs(dif), casas)}{u} em relação a {b}{ctx} "
            f"(IC95%: {fmt(li, casas)} a {fmt(ls, casas)}; {'+' if rel > 0 else ''}{fmt(rel, 1)}%"
            f"{'; ' + estat if estat else ''}; {p_txt(p)}).").replace(", (IC95%", " (IC95%")


DIAGNOSTICO_METODOS = ("A normalidade dos resíduos foi avaliada pelo gráfico quantil-quantil dos resíduos "
                       "padronizados com envelope simulado de 95% (Atkinson, 1985), e a homogeneidade das variâncias, "
                       "pelo gráfico de resíduos versus valores ajustados (Kozak & Piepho, 2018)")


def paragrafo_metodos(res, comparacao: str, software: str, unidade_exp: str = "[unidade experimental]",
                      fator_quant: Optional[str] = None, variavel: Optional[str] = None,
                      com_testes: bool = True) -> str:
    deline = res.delineamento
    fatores = " × ".join(res.fatores_trat).replace("_trat", "tratamentos")
    erros_txt = ""
    if "Parcela subdividida" in deline:
        erros_txt = (f" O efeito de {res.info['parcela']} foi testado contra o erro a (blocos × {res.info['parcela']}), "
                     f"e os efeitos de {res.info['subparcela']} e da interação, contra o erro b.")
    base = "em blocos casualizados" if "DBC" in deline else "em quadrado latino" if "DQL" in deline \
        else "inteiramente casualizado"
    esquema = (", em esquema fatorial com tratamento adicional" if "adicional" in deline
               else ", em esquema fatorial" if deline.startswith("Fatorial")
               else ", em esquema de parcelas subdivididas" if "subdividida" in deline
               else ", em esquema de faixas" if deline.startswith("Faixas") else "")
    txt = (f"O experimento foi conduzido em delineamento {base}{esquema}, "
           f"com os fatores {fatores} e {res.repeticoes} repetições; a unidade experimental foi {unidade_exp}. "
           f"Os dados de {variavel or res.resposta} foram submetidos à análise de variância.{erros_txt} "
           + DIAGNOSTICO_METODOS
           + ("; como complemento, aplicaram-se os testes de Shapiro-Wilk e de Levene (Brown-Forsythe). " if com_testes
              else ". "))
    if fator_quant:
        txt += (f"O fator quantitativo {fator_quant} foi analisado por regressão polinomial, com a escolha do modelo "
                "baseada na significância do termo de maior grau, na falta de ajuste e na plausibilidade biológica. ")
    if comparacao:
        txt += f"As médias dos fatores qualitativos foram comparadas pelo teste de {comparacao} (α = 0,05). "
    txt += f"As análises foram realizadas com {software}."
    return txt
