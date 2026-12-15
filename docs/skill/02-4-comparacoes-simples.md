# Seção 2.4 — Árvore rápida para comparações simples (sem estrutura de blocos)

> Parte da skill `analise-estatistica-e-comunicacao`, carregada sob demanda. A numeração das seções é a mesma da skill.

| Pergunta | Resposta | Grupos | Teste | Tamanho de efeito |
|----------|----------|--------|-------|-------------------|
| Diferença | Contínua | 2 independentes | **Welch t** (padrão; não teste a variância antes para escolher) | Diferença de médias em unidades + IC; Hedges g |
| Diferença | Contínua, muito assimétrica, n < 15 | 2 independentes | Mann-Whitney (testa dominância estocástica, não mediana) | Correlação rank-bisserial |
| Diferença | Contínua | 2 pareados | t pareado (Wilcoxon se as diferenças forem assimétricas) | Diferença média pareada + IC; d nas diferenças |
| Diferença | Contínua | ≥ 3 | ANOVA / Welch ANOVA; Kruskal-Wallis se as formas diferem | η²p ou ω² |
| Diferença | Binária | 2 independentes | Duas proporções (z) / Fisher exato se < 5 eventos por célula | Diferença absoluta + IC (Newcombe); razão de chances |
| Diferença | Binária | 2 pareados | McNemar | Razão de chances nos pares discordantes |
| Associação | Categórica × categórica | — | Qui-quadrado (esperado ≥ 5 por célula) / Fisher | V de Cramér |
| Associação | Contínua × contínua | — | Pearson (linear) / Spearman (monotônica) — escolher pela pergunta, não por pré-teste | r com IC; r² |
| Taxa | Contagem por exposição | 2+ | Poisson / binomial negativa com offset | Razão de taxas + IC |
| Mudança no tempo | Série temporal | — | Série temporal interrompida / regressão segmentada; sazonalidade | Mudança de nível e de inclinação |
