# Seções 5 a 7 — Poder, tamanho de efeito e multiplicidade

> Parte da skill `analise-estatistica-e-comunicacao`, carregada sob demanda. A numeração das seções é a mesma da skill.

## 5. Tamanho amostral e poder (antes de coletar)

Quatro quantidades: α, poder, tamanho de efeito e n. Fixando três, a quarta sai. Padrão: α = 0,05; poder = 0,80. Use **poder = 0,90** para decisões caras de reverter.

### 5.1 Experimentos agronômicos pelo CV

Com o CV residual esperado (de experimentos anteriores com a mesma variável, cultura e ambiente) e a diferença mínima relevante (δ, em % da média), o número de **repetições por tratamento** para comparar dois tratamentos (t bilateral, α = 0,05, poder = 0,80, t não central exato) é:

| CV (%) \ δ (%) | 10 | 15 | 20 | 30 |
|----------------|----|----|----|----|
| 5 | 6 | 4 | 3 | 2 |
| 10 | 17 | 9 | 6 | 4 |
| 15 | 37 | 17 | 10 | 6 |
| 20 | 64 | 29 | 17 | 9 |
| 25 | 100 | 45 | 26 | 12 |
| 30 | 143 | 64 | 37 | 17 |

Aproximação rápida: `r ≈ 2·(z₁₋α/₂ + z₁₋β)²·(CV/δ)² ≈ 15,7·(CV/δ)²`. Ela subestima para r pequeno; arredonde para cima e some 1–2 repetições, ou use a tabela.

A tabela é conservadora para ANOVA com muitos tratamentos (mais GL de resíduo) e otimista para modelos com vários estratos de erro (parcela subdividida: o fator da parcela tem poucos GL). Para modelos mistos, GLMMs e delineamentos complexos, **use simulação** (`simr` no R; simulação Monte Carlo em Python): gere dados com o efeito e as variâncias assumidas, ajuste o modelo planejado e conte a fração de rejeições.

### 5.2 Outros casos

- Duas médias: `n por grupo = 2·(z₁₋α/₂ + z₁₋β)² / d²`, d = δ/DP.
- Duas proporções: `n por grupo = (z₁₋α/₂ + z₁₋β)²·[p₁(1−p₁) + p₂(1−p₂)] / (p₂ − p₁)²`.
- ANOVA de um fator: f de Cohen, `f = √(η²/(1−η²))` (`statsmodels FTestAnovaPower` devolve o **n total**; `pwr::pwr.anova.test` devolve o **n por grupo**).
- Corporativo/testes A/B: o n necessário costuma ser muito maior que o intuitivo (taxa base 8%, aumento relativo de 10% → ~28.500 por grupo).

### 5.3 Depois da coleta

- **Proibido: poder "observado" (post hoc)**. É função direta do p-valor e não acrescenta informação.
- Permitido: **análise de sensibilidade** (qual efeito o desenho tinha 80% de poder para detectar) e, principalmente, o **IC**, que mostra quais efeitos continuam compatíveis com os dados.
- **Maldição do vencedor**: em estudos com pouco poder, os efeitos que atingem significância são superestimados. Não planeje decisões com base no ponto estimado de um estudo pequeno.

---

## 6. Tamanho de efeito e intervalos

### 6.1 O que relatar, em ordem

1. **Efeito em unidades do domínio** (kg ha⁻¹, g planta⁻¹, dias, pontos de nota, R$) **com IC95%**.
2. **Efeito relativo** (% em relação à testemunha) com IC, quando fizer sentido.
3. **Medida padronizada** (para comparar estudos): η²p ou ω² (ANOVA; ω² é menos viesado), Hedges g (duas médias), r (correlação), razão de chances/razão de taxas (GLM), R² e RMSE (regressão).

As faixas de Cohen (d: 0,2 / 0,5 / 0,8; r: 0,1 / 0,3 / 0,5; V de Cramér: 0,1 / 0,3 / 0,5) são convenções da psicologia, não leis. **Ancore sempre no limiar de relevância prática definido no Portão.**

### 6.2 Qual intervalo

| Quantidade | Intervalo |
|------------|-----------|
| Proporção única | Wilson |
| Diferença de proporções | Newcombe (híbrido de Wilson) |
| Diferença de médias | Welch t, ou IC do contraste no modelo (`emmeans`) |
| Parâmetros de curva (ED50, dose ótima, platô) | Método delta, perfil de verossimilhança ou bootstrap |
| Estatísticas derivadas ou estranhas (razões, % de controle) | Bootstrap percentil (≥ 10.000 reamostragens, semente fixada) |
| GLM com ligação log/logit | IC na escala da ligação, retrotransformado (razão) |

### 6.3 Ler o intervalo contra o limiar de relevância

| Posição do IC | Leitura | Ação |
|---------------|---------|------|
| Inteiro acima do limiar | Efeito real e relevante | Recomendar |
| Acima de zero, cruza o limiar | Efeito real, relevância incerta | Mais dados ou decisão pelo custo, declarada |
| Cruza zero, **estreito** | Não há efeito relevante | Único caso em que "não há diferença relevante" é honesto |
| Cruza zero, **largo** | Inconclusivo: o estudo não respondeu | Relatar como inconclusivo e dizer o maior efeito não descartado |

As duas últimas linhas são idênticas num teste de significância e são conclusões opostas. Esse é o argumento mais forte para relatar intervalos.

**Para afirmar equivalência** (ex.: "o produto alternativo é tão bom quanto o padrão"): teste de equivalência **TOST** contra margem definida a priori, ou ROPE bayesiano. p > 0,05 não é evidência de equivalência.

---

## 7. Comparações múltiplas e integridade

- Probabilidade de ao menos um falso positivo com α = 0,05 e m testes independentes: 3 → 14%; 10 → 40%; 20 → 64%.
- **A melhor defesa é uma variável principal e contrastes definidos antes dos dados.** Correções reduzem o dano; o pré-planejamento o evita.
- Defina a família: todas as comparações que sustentam a mesma conclusão. Variáveis secundárias = exploratórias, FDR, geradoras de hipótese.
- **Parada opcional**: olhar os dados repetidamente e parar quando p < 0,05 eleva o falso positivo real para ~20–30%. Use horizonte fixo, ou desenho sequencial com gasto de α (O'Brien-Fleming). Se já aconteceu: relatar como exploratório.
- **p-hacking silencioso**: trocar a variável, o teste, a transformação, os outliers ou o subconjunto até "dar". Registre todas as análises tentadas e relate as planejadas, inclusive as não significativas.
- "A diferença entre significativo e não significativo não é, ela própria, significativa": para dizer que o efeito difere entre dois ambientes/doses/cultivares, teste a **interação**, não compare dois p-valores.

---
