"""Análise completa a partir de uma configuração: ANOVA → diagnóstico → comparações/regressão → figuras → relatório."""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np
import pandas as pd
import scipy

from . import __version__
from . import anova as av
from . import comparacoes as cp
from . import graficos as gr
from . import regressao as rg
from . import relatorio as rl
from .diagnostico import diagnosticar
from .glm import glm_tratamentos
from .nucleo import casas_sugeridas, fmt, fmt_p, ordem_niveis, p_txt, tabela_markdown
from .script_r import gerar_script_r


def _json(o: Any):
    if is_dataclass(o):
        return {k: _json(v) for k, v in asdict(o).items() if k not in ("funcao", "dados")}
    if isinstance(o, dict):
        return {str(k): _json(v) for k, v in o.items() if k not in ("dados_fatorial",)}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, pd.DataFrame):
        return None
    if callable(o):
        return None
    return o


def _escolher_metodo(cfg: dict, niveis: list[str]) -> str:
    m = cfg.get("comparacao", "auto").lower()
    if m != "auto":
        return m
    if cfg.get("controle") and cfg["controle"] in niveis:
        return "dunnett"
    return "scott-knott" if len(niveis) >= 8 else "tukey"


def _comparar(tm: av.TabelaMedias, cfg: dict):
    metodo = _escolher_metodo(cfg, tm.niveis)
    alfa = cfg.get("alfa", 0.05)
    if metodo == "dunnett":
        return cp.dunnett(tm, cfg["controle"], alfa)
    if metodo == "scott-knott":
        return cp.scott_knott(tm, alfa)
    return cp.tukey(tm, alfa)


def _ler(cfg: dict, base: str) -> pd.DataFrame:
    caminho = cfg["dados"] if os.path.isabs(cfg["dados"]) else os.path.join(base, cfg["dados"])
    if caminho.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(caminho, sheet_name=cfg.get("planilha", 0))
    return pd.read_csv(caminho, sep=cfg.get("sep", ","), decimal=cfg.get("decimal", "."))


def _rodar_anova(df: pd.DataFrame, cfg: dict) -> av.ResultadoAnova:
    dl = cfg["delineamento"].lower()
    y = cfg["resposta"]
    if dl == "dic":
        return av.dic(df, y, cfg["tratamento"])
    if dl == "dbc":
        return av.dbc(df, y, cfg["tratamento"], cfg["bloco"])
    if dl == "dql":
        return av.dql(df, y, cfg["tratamento"], cfg["linha"], cfg["coluna"])
    if dl == "fatorial":
        return av.fatorial(df, y, cfg["fatores"], cfg.get("bloco"))
    if dl == "fatorial_adicional":
        a, b = cfg["fatores"]
        return av.fatorial_adicional(df, y, a, b, cfg["adicional"], cfg.get("bloco"))
    if dl == "subdividida":
        return av.parcela_subdividida(df, y, cfg["parcela"], cfg["subparcela"], cfg["bloco"],
                                      cfg.get("parcelas_em", "DBC"))
    if dl == "faixas":
        a, b = cfg["fatores"]
        return av.faixas(df, y, a, b, cfg["bloco"])
    raise ValueError(f"Delineamento desconhecido: {dl}")


def analisar(cfg: dict, saida: str, base: str = ".") -> dict:
    os.makedirs(os.path.join(saida, "figuras"), exist_ok=True)
    df = _ler(cfg, base)
    dl = cfg["delineamento"].lower()
    if dl in ("glm", "ll4", "linear_plato"):
        return _analisar_especial(df, cfg, saida)

    alfa = cfg.get("alfa", 0.05)
    res = _rodar_anova(df, cfg)
    casas = cfg.get("casas", casas_sugeridas(res.dados[res.resposta]))
    unidade = cfg.get("unidade", "")
    rotulo = cfg.get("rotulo", res.resposta)
    variavel = cfg.get("variavel") or _variavel(rotulo)
    quant = set(cfg.get("quantitativos", []))
    perfil = cfg.get("perfil", "tcc")
    diag = diagnosticar(res, alfa)
    gr.grafico_residuos(res, os.path.join(saida, "figuras", "residuos.png"))

    fatores = [f for f in res.fatores_trat if f != "_trat"] if "adicional" in res.info else list(res.fatores_trat)
    resultados: dict[str, Any] = {"fatores": {}, "desdobramentos": [], "regressoes": {}}
    secoes: list[str] = []
    figuras: list[str] = ["figuras/residuos.png"]
    frases: list[str] = []

    def tratar_fator(fator: str, tm: av.TabelaMedias, rotulo_contexto: str, nome_arq: str, dados_sub=None,
                     contexto: str = ""):
        bloco_txt = []
        if fator in quant:
            reg = rg.regressao_polinomial(res, fator, alfa=alfa, tm=tm)
            ponto = None
            if reg.grau_recomendado == 2:
                xr = (float(reg.niveis_x.min()), float(reg.niveis_x.max()))
                ponto = rg.ponto_otimo(reg.modelos[2], xr)
                if cfg.get("precos"):
                    pz = cfg["precos"]
                    mee = rg.ponto_otimo(reg.modelos[2], xr, pz["insumo"] / pz["produto"])
                    resultados["regressoes"][f"{rotulo_contexto}_MEE"] = _json(mee)
                    if mee is not None:
                        bloco_txt.append(
                            f"Dose de máxima eficiência econômica (Px/Py = {fmt(pz['insumo'] / pz['produto'], 3)}): "
                            f"x = {fmt(mee.x, 2)} (IC95%: {fmt(mee.li, 2)} a {fmt(mee.ls, 2)})"
                            + ("" if mee.dentro_da_faixa else " — fora da faixa testada") + ".")
            arq = f"figuras/{nome_arq}_regressao.png"
            gr.grafico_regressao(res, reg, rotulo_x=fator, rotulo_y=rotulo, arquivo=os.path.join(saida, arq), ponto=ponto)
            figuras.append(arq)
            linhas = [[r["fonte"], fmt(r["gl"], 0), fmt(r["qm"], casas), fmt(r["f"], 2), fmt_p(r["p"])]
                      for r in reg.decomposicao]
            bloco_txt.append(f"#### Regressão: {rotulo_contexto}\n\n" +
                             tabela_markdown(linhas, ["Efeito", "GL", "QM", "F", "p"]))
            if reg.grau_recomendado:
                mdl = reg.modelos[reg.grau_recomendado]
                bloco_txt.append(f"Modelo recomendado: **{mdl.equacao()}**, R² (sobre as médias) = {fmt(mdl.r2, 2)}. "
                                 f"{reg.justificativa}")
                if ponto:
                    bloco_txt.append(
                        f"{ponto.tipo.capitalize()}: x = {fmt(ponto.x, 2)} (IC95%: {fmt(ponto.li, 2)} a {fmt(ponto.ls, 2)}), "
                        f"ŷ = {fmt(ponto.y, casas)}" + ("" if ponto.dentro_da_faixa else
                                                       " — **fora da faixa testada: não usar como recomendação**") + ".")
            else:
                bloco_txt.append(reg.justificativa)
            bloco_txt.append(f"![{rotulo_contexto}]({arq})")
            if reg.grau_recomendado:
                mdl = reg.modelos[reg.grau_recomendado]
                txt = (f"{variavel.capitalize()} respondeu a {fator}{(', ' + contexto + ',') if contexto else ''} segundo o modelo "
                       f"{'linear' if reg.grau_recomendado == 1 else 'quadrático' if reg.grau_recomendado == 2 else 'cúbico'} "
                       f"{mdl.equacao()} (R² = {fmt(mdl.r2, 2)}; {p_txt(mdl.p_termo)} para o termo de maior grau)")
                if ponto and ponto.dentro_da_faixa:
                    txt += (f"; máxima eficiência técnica em {fmt(ponto.x, 2)} (IC95%: {fmt(ponto.li, 2)} a "
                            f"{fmt(ponto.ls, 2)}), com ŷ = {fmt(ponto.y, casas)} {unidade}")
                frases.append(txt + ".")
            secoes.extend(bloco_txt)
            resultados["regressoes"][rotulo_contexto] = {
                "decomposicao": reg.decomposicao, "grau_recomendado": reg.grau_recomendado,
                "justificativa": reg.justificativa,
                "modelos": {g: {"coef": m.coef.tolist(), "r2": m.r2, "p_termo": m.p_termo,
                                "p_falta_ajuste": m.p_falta_ajuste} for g, m in reg.modelos.items()},
                "ponto_otimo": _json(ponto)}
            return
        comp = _comparar(tm, cfg)
        arq = f"figuras/{nome_arq}_medias.png"
        gr.grafico_medias(res if dados_sub is None else _sub(res, dados_sub), tm, comp, rotulo_y=rotulo,
                          rotulo_x=fator, arquivo=os.path.join(saida, arq), fator=fator, alfa=alfa)
        figuras.append(arq)
        bloco_txt.append(f"#### {rotulo_contexto} ({comp.metodo})\n\n" +
                         rl.tabela_medias_md(tm, comp, casas, unidade, fator) + f"\n\n![{rotulo_contexto}]({arq})")
        if comp.metodo == "Dunnett":
            arq2 = f"figuras/{nome_arq}_diferencas.png"
            gr.grafico_diferencas(comp, unidade, cfg.get("limiar_relevancia"), os.path.join(saida, arq2))
            figuras.append(arq2)
            bloco_txt.append(f"![Diferenças vs. testemunha]({arq2})")
            ref = tm.medias[tm.niveis.index(cfg["controle"])]
            for p in comp.pares:
                frases.append(rl.frase_diferenca(p.a, p.b, p.diferenca, p.li, p.ls, ref, unidade, p.p, casas,
                                                 variavel=variavel, contexto=contexto))
        elif comp.metodo == "Scott-Knott":
            grupos = sorted(set(comp.letras.values()))
            topo = [nv for nv in tm.niveis if comp.letras[nv] == "a"]
            frases.append(f"Pelo agrupamento de Scott-Knott{(', ' + contexto + ',') if contexto else ''} os níveis de "
                          f"{fator} formaram {len(grupos)} grupo(s); o grupo superior ({', '.join(topo)}) teve média de "
                          f"{fmt(float(np.mean([tm.medias[tm.niveis.index(v)] for v in topo])), casas)}{(' ' + unidade) if unidade else ''}.")
        elif comp.pares:
            i_max, i_min = int(np.argmax(tm.medias)), int(np.argmin(tm.medias))
            par = next(p for p in comp.pares if {p.a, p.b} == {tm.niveis[i_max], tm.niveis[i_min]})
            sinal = 1 if par.a == tm.niveis[i_max] else -1
            frases.append(rl.frase_diferenca(tm.niveis[i_max], tm.niveis[i_min], sinal * par.diferenca,
                                             min(sinal * par.li, sinal * par.ls), max(sinal * par.li, sinal * par.ls),
                                             tm.medias[i_min], unidade, par.p, casas, "",
                                             variavel=variavel, contexto=contexto))
        resultados["fatores"][rotulo_contexto] = _json(comp)
        secoes.extend(bloco_txt)

    # ----- fatores e interação
    p_int = None
    if len(fatores) >= 2:
        nome_int = f"{fatores[0]}:{fatores[1]}"
        try:
            p_int = res.linha(nome_int).p
        except KeyError:
            p_int = None
    if len(fatores) == 2 and p_int is not None and p_int < alfa:
        a, b = fatores
        secoes.append(f"### Interação {a} × {b} significativa (p = {fmt_p(p_int)}): desdobramento\n\n"
                      "Os efeitos principais não são interpretados isoladamente.")
        arq = "figuras/interacao.png"
        qm_i, gl_i = (av.erro_combinado_subdividida(res) if "subdividida" in res.delineamento
                      else list(res.erros.values())[-1])
        gr.grafico_interacao(res if "adicional" not in res.info else _sub(res, res.info["dados_fatorial"]),
                             a, b, rotulo, os.path.join(saida, arq), alfa, qm_i, gl_i)
        figuras.append(arq)
        secoes.append(f"![Interação]({arq})")
        for fator, dentro in ((a, b), (b, a)):
            desd = av.desdobramento(res, fator, dentro)
            resultados["desdobramentos"].extend(desd)
            linhas = [[x["fonte"], fmt(x["gl"], 0), fmt(x["qm"], casas), fmt(x["f"], 2), fmt_p(x["p"])] for x in desd]
            secoes.append(f"#### {fator} dentro de {dentro}\n\n" +
                          tabela_markdown(linhas, ["Fonte", "GL", "QM", "F", "p"]) +
                          f"\n\n*Erro usado: {desd[0]['erro']} (QM = {fmt(desd[0]['qm_erro'], casas)}; "
                          f"GL = {fmt(desd[0]['gl_erro'], 1)}).*")
            dados_f = res.info.get("dados_fatorial", res.dados)
            for x in desd:
                sub = dados_f[dados_f[dentro] == x["nivel"]]
                niveis = ordem_niveis(sub[fator])
                g = sub.groupby(fator)[res.resposta]
                tm = av.TabelaMedias(niveis, np.array([g.get_group(v).mean() for v in niveis]),
                                     int(g.size().iloc[0]), x["qm_erro"], x["gl_erro"], x["erro"])
                if x["p"] < alfa or fator in quant:
                    tratar_fator(fator, tm, f"{fator} em {dentro} = {x['nivel']}",
                                 f"{fator}_em_{dentro}_{x['nivel']}".replace(" ", "_"), dados_sub=sub,
                                 contexto=f"com {dentro} = {x['nivel']}")
                else:
                    secoes.append(f"#### {fator} em {dentro} = {x['nivel']}\n\nEfeito não significativo "
                                  f"({p_txt(x['p'])}).\n\n" + rl.tabela_medias_md(tm, None, casas, unidade, fator))
    else:
        if p_int is not None:
            secoes.append(f"Interação {fatores[0]} × {fatores[1]} não significativa (p = {fmt_p(p_int)}): "
                          "efeitos principais interpretados; \"não detectada\" não significa \"ausente\".")
        for fator in fatores:
            dados_f = res.info.get("dados_fatorial")
            tm = av.medias(res, fator if "adicional" not in res.info else fator, dados_f)
            if "adicional" in res.info:
                tm.qm, tm.gl = res.erros[av.RESIDUO]
            p_f = res.linha(fator).p if fator in [ln.fonte for ln in res.linhas] else None
            if p_f is not None and p_f >= alfa and fator not in quant:
                secoes.append(f"#### {fator}\n\nEfeito não significativo (p = {fmt_p(p_f)}).\n\n" +
                              rl.tabela_medias_md(tm, None, casas, unidade, fator))
                continue
            tratar_fator(fator, tm, fator, fator.replace(" ", "_"), dados_sub=dados_f)
        if "adicional" in res.info:
            ln = res.linha("Fatorial vs. Adicional")
            d = res.dados
            ad = d[d["_trat"] == f"{res.info['adicional']} × {res.info['adicional']}"][res.resposta]
            fat = res.info["dados_fatorial"][res.resposta]
            qm, gl = res.erros[av.RESIDUO]
            dif = fat.mean() - ad.mean()
            ep = float(np.sqrt(qm * (1 / len(fat) + 1 / len(ad))))
            t = scipy.stats.t.ppf(1 - alfa / 2, gl)
            frases.append(rl.frase_diferenca("A média do fatorial", f"o tratamento adicional ({res.info['adicional']})",
                                             dif, dif - t * ep, dif + t * ep, ad.mean(), unidade, ln.p, casas,
                                             variavel=variavel))

    # ----- relatório
    tab_anova = rl.tabela_anova_md(res, casas, perfil)
    usa_anova_corpo = rl.PERFIS.get(perfil, rl.PERFIS["tcc"])["tabela_anova"]
    md = [f"# Análise de {rotulo}", "",
          f"*Gerado pelo agrostat {__version__} · perfil de destino: {perfil}*", "",
          "## Resumo", ""]
    md += [f"- {f}" for f in frases] or ["- Nenhum efeito de tratamento detectado com α = " + fmt(alfa, 2) + "."]
    md += ["", "## Delineamento e modelo", "",
           f"{res.delineamento}; {res.repeticoes} repetições; n = {len(res.dados)} unidades; "
           f"média geral = {fmt(res.media_geral, casas)} {unidade}.", ""]
    if usa_anova_corpo:
        md += ["### Análise de variância", "", tab_anova, ""]
    md += ["## Diagnóstico dos pressupostos", "", diag.resumo(), ""]
    md += [f"- ⚠ {a}" for a in diag.alertas] or ["- Sem alertas: resíduos compatíveis com os pressupostos."]
    md += ["", "![Resíduos](figuras/residuos.png)", "", "## Resultados", ""]
    for sec in secoes:
        md += [sec, ""]
    md += ["", "## Texto para métodos", "",
           rl.paragrafo_metodos(res, _nome_metodo(cfg, res), _software(),
                                cfg.get("unidade_experimental", "[unidade experimental]"),
                                ", ".join(quant) if quant else None, variavel), ""]
    if not usa_anova_corpo:
        md += ["## Anexo: análise de variância", "", tab_anova, ""]
    md += ["## Reprodutibilidade", "", f"{_software()}. Configuração usada: `config.json`. "
           "Script R equivalente para conferência: `analise_r.R`."]
    with open(os.path.join(saida, "relatorio.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    with open(os.path.join(saida, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(saida, "analise_r.R"), "w", encoding="utf-8") as fh:
        dlr = {"dic": "dic", "dbc": "dbc", "subdividida": "subdividida"}.get(dl, "dbc" if cfg.get("bloco") else "dic")
        fh.write(gerar_script_r(os.path.basename(cfg["dados"]), res.resposta,
                                cfg.get("fatores") or [cfg.get("tratamento") or res.fatores_trat[0]], dlr,
                                bloco=cfg.get("bloco"), parcela=cfg.get("parcela")))
    saida_json = {
        "versao": __version__, "delineamento": res.delineamento, "resposta": res.resposta,
        "anova": res.como_tabela().replace({np.nan: None}).to_dict(orient="records"),
        "erros": {k: {"qm": v[0], "gl": v[1], "cv": res.cv(k)} for k, v in res.erros.items()},
        "media_geral": res.media_geral, "repeticoes": res.repeticoes,
        "diagnostico": _json(diag), "frases": frases, "figuras": figuras, **_json(resultados),
    }
    with open(os.path.join(saida, "resultados.json"), "w", encoding="utf-8") as fh:
        json.dump(saida_json, fh, ensure_ascii=False, indent=2, default=lambda o: None)
    return saida_json


def _variavel(rotulo: str) -> str:
    """'Massa seca (g planta⁻¹)' -> 'a massa seca' para uso em frases."""
    base = rotulo.split(" (")[0].strip()
    return base[:1].lower() + base[1:] if base else "a resposta"


def _sub(res: av.ResultadoAnova, dados: pd.DataFrame) -> av.ResultadoAnova:
    import copy
    r = copy.copy(res)
    r.dados = dados
    return r


def _nome_metodo(cfg: dict, res) -> str:
    m = cfg.get("comparacao", "auto").lower()
    return {"tukey": "Tukey", "scott-knott": "Scott-Knott", "dunnett": "Dunnett"}.get(
        m, "Tukey (ou Scott-Knott com ≥ 8 níveis; Dunnett quando há testemunha definida)")


def _software() -> str:
    return (f"Python {platform.python_version()} com agrostat {__version__} "
            f"(numpy {np.__version__}, scipy {scipy.__version__}, pandas {pd.__version__})")


def _analisar_especial(df: pd.DataFrame, cfg: dict, saida: str) -> dict:
    dl = cfg["delineamento"].lower()
    alfa = cfg.get("alfa", 0.05)
    md = [f"# Análise de {cfg.get('rotulo', cfg.get('resposta', ''))}", ""]
    out: dict[str, Any] = {"versao": __version__, "delineamento": dl}
    if dl == "glm":
        r = glm_tratamentos(df, cfg["tratamento"], cfg["familia"], cfg.get("sucessos"), cfg.get("total"),
                            cfg.get("contagem"), cfg.get("exposicao"), cfg.get("bloco"), alfa)
        esc = "Proporção" if r.familia == "binomial" else "Taxa"
        linhas = [[nv, f"{fmt(r.estimativas[i], 3)} ({fmt(r.li[i], 3)} a {fmt(r.ls[i], 3)}) {r.letras[nv]}"]
                  for i, nv in enumerate(r.niveis)]
        gl = r.teste["gl"]
        md += ["## Modelo", "", f"GLM {r.familia} com {cfg['tratamento']}"
               + (f" + {cfg['bloco']} (fixo)" if cfg.get("bloco") else "") + f". Dispersão de Pearson φ = {fmt(r.dispersao, 2)}.",
               "", f"Teste de {cfg['tratamento']}: {r.teste['tipo']} = {fmt(r.teste['estatistica'], 2)}, GL = {gl}, "
               f"{p_txt(r.teste['p'])}.", "",
               tabela_markdown(linhas, [cfg["tratamento"], f"{esc} estimada (IC95%)"]), "",
               "*Letras iguais: não diferem (Tukey na escala da ligação, assintótico).*", ""]
        md += [f"- ⚠ {a}" for a in r.alertas]
        out.update(_json(r))
    else:
        x = pd.to_numeric(df[cfg["dose"]]).to_numpy(float)
        y = pd.to_numeric(df[cfg["resposta"]]).to_numpy(float)
        aj = rg.log_logistico4(x, y, alfa, tuple(cfg.get("ed", (50,)))) if dl == "ll4" else rg.linear_plato(x, y, alfa)
        arq = "figuras/curva.png"
        gr.grafico_curva(aj, x, y, cfg.get("dose"), cfg.get("rotulo", cfg["resposta"]), os.path.join(saida, arq),
                         escala_log=(dl == "ll4"))
        linhas = [[k, fmt(v, 4), fmt(aj.ep[k], 4), f"{fmt(aj.ic[k][0], 4)} a {fmt(aj.ic[k][1], 4)}"]
                  for k, v in aj.parametros.items()]
        md += [f"## {aj.modelo}", "", tabela_markdown(linhas, ["Parâmetro", "Estimativa", "EP", "IC95%"]), "",
               f"RMSE = {fmt(aj.rmse, 3)} ({aj.gl} GL)."]
        for nome, v in aj.derivados.items():
            if isinstance(v, dict):
                md.append(f"- **{nome}** = {fmt(v['valor'], 3)} (IC95%: {fmt(v['li'], 3)} a {fmt(v['ls'], 3)})")
            else:
                md.append(f"- **{nome}** = {fmt(v, 3)}")
        md += ["", f"![Curva]({arq})"]
        out.update(_json(aj))
    md += ["", "## Reprodutibilidade", "", _software() + "."]
    with open(os.path.join(saida, "relatorio.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    with open(os.path.join(saida, "resultados.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, default=lambda o: None)
    return out
