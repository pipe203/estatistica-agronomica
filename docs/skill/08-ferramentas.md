# Seção 8 — Pacotes por necessidade (R e Python)

> Parte da skill `analise-estatistica-e-comunicacao`, carregada sob demanda. A numeração das seções é a mesma da skill.

| Necessidade | R | Python |
|-------------|---|--------|
| ANOVA de delineamentos clássicos (DIC, DBC, DQL, fatoriais, subdivididas, adicional) com testes de médias e regressão | `ExpDes.pt`, `agricolae`, `ScottKnott` | `statsmodels` (`ols` + `anova_lm`), `pingouin` |
| Modelos mistos | `lme4` + `lmerTest` (Kenward-Roger via `pbkrtest`), `nlme` (estruturas de correlação e variâncias heterogêneas), `glmmTMB` | `statsmodels.MixedLM` (limitado: efeitos cruzados são trabalhosos e não há GL de Kenward-Roger; declare a limitação) |
| GLM/GLMM (binomial, Poisson, binomial negativa, Gama, beta, inflacionado de zeros) | `glmmTMB`, `lme4::glmer` | `statsmodels.GLM` |
| Médias marginais, contrastes, letras | `emmeans`, `multcomp`, `multcompView` | `statsmodels` contrastes; `scikit-posthocs` |
| Diagnóstico | `DHARMa`, `performance`, `car` | `statsmodels` (resíduos, influência), `scipy.stats` |
| Dose-resposta | `drc` | `scipy.optimize.curve_fit` (IC por bootstrap) |
| Ordinal | `ordinal` (`clm`, `clmm`) | `statsmodels OrderedModel` |
| G×E e estabilidade | `metan` | — |
| Espacial | `SpATS`, `nlme` | — |
| Poder | `pwr`, `simr` | `statsmodels.stats.power`, simulação |
| Bayesiano (opcional) | `brms` | `pymc` + `arviz` (definir IC de 95% explicitamente) |
