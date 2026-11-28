"""Gera script R pronto para o que este motor não faz: modelos mistos, desbalanceamento, GLMM e medidas repetidas."""

from __future__ import annotations

from typing import Optional, Sequence

CABECALHO = """# Script gerado pelo agrostat (pipe203/estatistica-agronomica)
# Pacotes: install.packages(c("lme4","lmerTest","emmeans","multcomp","multcompView","DHARMa","glmmTMB","performance","ggplot2"))
suppressPackageStartupMessages({{
  library(lme4); library(lmerTest); library(emmeans); library(multcomp)
  library(multcompView); library(DHARMa); library(glmmTMB); library(performance); library(ggplot2)
}})
options(contrasts = c("contr.sum", "contr.poly"))
dados <- read.csv("{arquivo}", sep = "{sep}", dec = "{dec}", stringsAsFactors = TRUE)
"""


def gerar_script_r(arquivo_csv: str, resposta: str, tratamentos: Sequence[str], delineamento: str,
                   bloco: Optional[str] = None, parcela: Optional[str] = None, unidade: Optional[str] = None,
                   tempo: Optional[str] = None, familia: str = "gaussian", total: Optional[str] = None,
                   ambiente: Optional[str] = None, sep: str = ",", dec: str = ".",
                   covariavel: Optional[str] = None) -> str:
    """delineamento: 'dic', 'dbc', 'subdividida', 'medidas_repetidas', 'conjunta'.
    familia: 'gaussian', 'binomial' (informe total), 'poisson', 'nbinom2', 'beta'."""
    fatores = list(tratamentos)
    fix = " * ".join(fatores)
    aleat = []
    if bloco and delineamento in ("dbc", "subdividida", "medidas_repetidas"):
        aleat.append(f"(1 | {bloco})")
    if delineamento == "subdividida" and parcela:
        aleat.append(f"(1 | {bloco}:{parcela})")
    if delineamento == "conjunta" and ambiente:
        fix = f"{fix}"
        aleat += [f"(1 | {ambiente})", f"(1 | {ambiente}:{bloco})" if bloco else "", f"(1 | {ambiente}:{fatores[0]})"]
        aleat = [a for a in aleat if a]
    cols_fat = fatores + [c for c in (bloco, parcela, unidade, tempo, ambiente) if c]
    s = CABECALHO.format(arquivo=arquivo_csv, sep=sep, dec=dec)
    s += "".join(f'dados${c} <- factor(dados${c})\n' for c in cols_fat)
    if delineamento == "medidas_repetidas":
        s += f"""
# Medidas repetidas no tempo: estrutura de correlação escolhida por AIC (REML, mesmos efeitos fixos)
library(nlme)
dados${tempo}_num <- as.numeric(as.character(dados${tempo}))
f <- {resposta} ~ {fix} * {tempo}
m_cs  <- lme(f, random = ~ 1 | {unidade}, data = dados, method = "REML")
m_ar1 <- update(m_cs, correlation = corAR1(form = ~ 1 | {unidade}))
m_car <- update(m_cs, correlation = corCAR1(form = ~ {tempo}_num | {unidade}))
print(AIC(m_cs, m_ar1, m_car))
modelo <- m_ar1  # troque pelo de menor AIC
print(anova(modelo))
emm <- emmeans(modelo, ~ {fatores[0]} | {tempo})
print(cld(emm, Letters = letters, adjust = "tukey"))
"""
        return s
    if covariavel:
        fix = f"{covariavel} + {fix}"   # médias do emmeans saem ajustadas no valor médio da covariável
    rand = (" + " + " + ".join(aleat)) if aleat else ""
    if familia == "gaussian":
        if aleat:
            s += f"\nmodelo <- lmer({resposta} ~ {fix}{rand}, data = dados, REML = TRUE)\n"
            s += 'print(anova(modelo, ddf = "Kenward-Roger"))\n'
        else:
            s += f"\nmodelo <- lm({resposta} ~ {fix}, data = dados)\nprint(car::Anova(modelo, type = 3))\n"
        s += "print(check_model(modelo))\n"
    else:
        fam = {"binomial": "binomial", "poisson": "poisson", "nbinom2": "nbinom2", "beta": "beta_family()"}[familia]
        lhs = f"cbind({resposta}, {total} - {resposta})" if familia == "binomial" else resposta
        if familia == "binomial" and unidade:
            aleat.append(f"(1 | {unidade})")  # superdispersão entre unidades
            rand = " + " + " + ".join(aleat)
        s += f"\nmodelo <- glmmTMB({lhs} ~ {fix}{rand}, family = {fam}, data = dados)\n"
        s += "print(car::Anova(modelo, type = 3))\n"
        s += "sim <- simulateResiduals(modelo); plot(sim); print(testDispersion(sim)); print(testZeroInflation(sim))\n"
    for f in fatores:
        s += f"""
emm_{f} <- emmeans(modelo, ~ {f}{', type = "response"' if familia != "gaussian" else ''})
print(emm_{f})
print(cld(emm_{f}, Letters = letters, adjust = "tukey"))
print(confint(pairs(emm_{f}, adjust = "tukey")))
"""
    if len(fatores) == 2:
        a, b = fatores
        s += f"""
# Interação: efeitos simples
print(cld(emmeans(modelo, ~ {a} | {b}), Letters = letters, adjust = "tukey"))
print(cld(emmeans(modelo, ~ {b} | {a}), Letters = letters, adjust = "tukey"))
"""
    s += "\nsink('versoes.txt'); print(sessionInfo()); sink()\n"
    return s
