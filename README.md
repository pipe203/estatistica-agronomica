# estatistica-agronomica (agrostat)

Motor de análise de experimentos agronômicos usado pela skill **analise-estatistica-e-comunicacao** do Claude.
Depende só de `numpy`, `scipy`, `pandas` e `matplotlib`, então roda em qualquer ambiente Python sem instalar nada.

## O que faz

| Área | Conteúdo |
|------|----------|
| ANOVA (dados balanceados) | DIC, DBC, DQL, fatorial 2–3 fatores (DIC/DBC), fatorial + tratamento adicional, parcela subdividida (DBC/DIC), faixas — cada efeito testado contra o erro correto |
| Comparações | Tukey, Dunnett (bilateral, valor crítico exato), Scott-Knott, contrastes com teste de ortogonalidade, letras pelo algoritmo inserir-absorver |
| Interação | Desdobramento com o erro certo (erro combinado de Satterthwaite na subdividida) |
| Fatores quantitativos | Regressão polinomial dentro da ANOVA (linear, quadrático, cúbico, desvios), escolha do grau, dose de máxima eficiência técnica e econômica com IC (delta), linear-platô, log-logístico 4p (ED50/EDp) |
| Contagens e proporções | GLM binomial (germinação) e Poisson (contagens, com offset) com bloco fixo, quasi para superdispersão, médias na escala da resposta |
| Diagnóstico | Shapiro-Wilk e Q-Q nos resíduos, Levene (Brown-Forsythe), Bartlett, não aditividade de Tukey, resíduos extremos, alertas em português |
| Planejamento | Repetições necessárias pelo CV (t não central exato), diferença mínima detectável |
| Saída | `relatorio.md` (resumo em frases com efeito + IC + p, tabelas, texto de métodos), `resultados.json`, figuras 300 dpi (pontos + média + IC95%, vírgula decimal, paleta para daltônicos), `analise_r.R` para conferência |

## Uso

```bash
python -m agrostat --config exemplos/fatorial_dbc.json --saida resultados/
```

```json
{
  "dados": "fatorial_dbc.csv",
  "delineamento": "fatorial",
  "resposta": "ms_parte_aerea",
  "fatores": ["formulacao", "regime"],
  "bloco": "bloco",
  "comparacao": "auto",
  "unidade": "g planta⁻¹",
  "rotulo": "Massa seca da parte aérea (g planta⁻¹)",
  "unidade_experimental": "um vaso de 5 L com duas plantas",
  "perfil": "tcc"
}
```

`delineamento`: `dic`, `dbc`, `dql`, `fatorial`, `fatorial_adicional`, `subdividida`, `faixas`, `glm`, `ll4`, `linear_plato`.
`comparacao`: `auto` (Dunnett se houver `controle`; Scott-Knott com ≥ 8 níveis; senão Tukey), `tukey`, `scott-knott`, `dunnett`.
Outras chaves: `quantitativos` (lista de fatores tratados por regressão), `controle`, `adicional`, `parcela`/`subparcela`,
`precos` (`{"insumo": Px, "produto": Py}` para dose econômica), `limiar_relevancia`, `alfa`, `perfil`
(`tcc`, `pab`, `asa-cssa-sssa`, `jas`, `embrapa`, `divulgacao`), `familia`/`sucessos`/`total`/`contagem`/`exposicao` (GLM),
`dose`/`ed` (curvas), `sep`/`decimal` (CSV), `planilha` (Excel).

## Validação

`python -m pytest validacao -q` — 40 testes, três níveis de referência:

1. **Resultados publicados**: ANOVA e Tukey do conjunto `PlantGrowth` idênticos à saída do R (`aov`, `TukeyHSD`);
   valores críticos de Tukey e Dunnett iguais às tabelas impressas.
2. **Implementações independentes**: fórmulas clássicas de livro (DBC, DQL, fatorial, parcela subdividida, faixas,
   fatorial + adicional), polinômios ortogonais, `scipy.stats.tukey_hsd` e `scipy.stats.dunnett`, GLM contra
   maximização direta da verossimilhança, não aditividade contra regressão.
3. **Propriedades e recuperação de parâmetros**: Scott-Knott, letras, dose ótima, ED50, linear-platô, tabela de repetições,
   e o conteúdo dos relatórios dos exemplos.

## O que não faz (use o script R gerado em `agrostat.script_r`)

Dados desbalanceados ou com parcela perdida, modelos mistos (efeito aleatório), GLMM, medidas repetidas no tempo com
estrutura de correlação, análise conjunta de vários ambientes, modelos espaciais, regressão beta e ordinal.
O motor recusa dados desbalanceados e subamostras tratadas como repetição em vez de produzir um resultado errado.

Licença MIT.
