# Seções 11.2 a 12 — Relatório, entrega, verificação, auditoria e erros a impedir

> Parte da skill `analise-estatistica-e-comunicacao`, carregada sob demanda. A numeração das seções é a mesma da skill.

### 11.2 Relatório de resultados

```
【Resumo em 4 linhas】achado · incerteza · decisão · ressalva
【Dados】n por tratamento, faltantes, valores atípicos e o que foi feito
【Modelo ajustado】especificação final + desvios do plano
【Diagnóstico】resíduos, homogeneidade, superdispersão → decisão
【Resultados】tabela/figura + efeito em unidades + IC + estatística do teste
【Comparações】método, família, correção
【Interpretação prática】relevância vs. limiar; condições de validade
【Limitações】ambientes, poder, generalização
【Texto pronto】parágrafo de métodos + parágrafo de resultados
【Reprodutibilidade】script, semente, versões
```

### 11.3 Entrega

- **Relatório**: documento editável (tipo Docs, quando a sessão oferecer) montado a partir do `relatorio.md` e das figuras do motor, nunca o markdown cru. Ordem: resumo em quatro linhas → delineamento e modelo → diagnóstico → resultados (tabela + figura por variável) → texto de métodos → reprodutibilidade.
- **Apresentação**: tipo Slides, um resultado por slide com título-afirmação (Seção 10.4) e as figuras do motor.
- **Figuras**: as do motor já seguem o padrão (pontos + média + IC95%, vírgula decimal, paleta para daltônicos, 300 dpi). Para gráficos novos, siga a skill de visualização de dados se ela estiver disponível.
- **Arquivos de apoio**: entregue `resultados.json`, `config.json` e `analise_r.R` quando o usuário for publicar ou auditar.

### 11.4 Verificação independente (artigo, defesa, laudo, decisão cara)

1. Rode a suíte de validação do motor na sessão (Seção 13.1) antes de confiar nele.
2. Peça a um segundo agente, que não viu a análise, para refazer o resultado principal a partir dos dados brutos com ferramenta diferente (R via `analise_r.R`, ou statsmodels). Diferença acima da 3ª casa decimal: investigar antes de entregar.
3. Confira à mão uma média e um CV contra a planilha original.

### 11.5 Auditoria da análise de terceiros

1. Qual era a unidade experimental e há subamostras tratadas como repetições?
2. O modelo respeita o delineamento (blocos, parcelas, ambientes, tempo)?
3. Quantas comparações foram feitas no total, inclusive as não relatadas? Havia variável principal pré-definida?
4. A distribuição usada é compatível com a variável?
5. Doses foram tratadas como fator qualitativo?
6. Os resultados nulos são interpretados como "sem efeito"?
7. Refaça a conta a partir dos dados brutos com o modelo correto e mostre a diferença.

---

## 12. Erros que esta skill existe para impedir

| Erro | Correção |
|------|----------|
| Subamostras (plantas no vaso, folhas na planta, leituras repetidas) como repetições | Média por unidade ou efeito aleatório da unidade |
| ANOVA de um fator em dados com blocos, parcelas ou ambientes agrupados | Modelo com todos os estratos do delineamento |
| Letras de Tukey entre doses | Regressão/curva com IC dos parâmetros |
| Testar A na parcela subdividida contra o resíduo da subparcela | Erro a (bloco × A) |
| Interpretar efeitos principais com interação significativa | Desdobramento |
| Arco-seno/raiz em porcentagens e contagens por hábito | GLM binomial, beta, Poisson/binomial negativa |
| Trocar de teste porque Shapiro deu p = 0,04 | Decidir pelos resíduos, pela variável e pelo delineamento |
| Pedir Bartlett por costume; ler QQ-plot sem envelope | Levene (Brown-Forsythe) + resíduos vs. ajustados; QQ com envelope simulado |
| Usar como covariável algo medido depois do tratamento | Covariável medida antes; testar o tratamento sobre ela |
| Student t com variâncias desiguais / pré-teste de variância | Welch por padrão |
| "p = 0,08, tendência" (fora de periódico que aceita) | Relatar IC e o maior efeito não descartado |
| Poder observado para explicar resultado nulo | Sensibilidade do desenho + IC |
| Vinte variáveis, manchete na única significativa | Variável principal pré-definida; FDR nas demais |
| Comparar p-valores entre subgrupos para dizer que o efeito difere | Testar a interação |
| Escolher a curva pelo maior R² | Plausibilidade + falta de ajuste + resíduos + AIC |
| Extrapolar dose ótima fora da faixa testada | Restringir à faixa ou testar novas doses |
| Barra + EP com n = 4, sem pontos | Pontos individuais + média + IC |
| Um ambiente apresentado como recomendação geral | Escopo condicional; repetir em safras/locais |
| Excluir valor atípico porque "atrapalha" | Causa documentada + análise de sensibilidade |
| Conclusão causal em dados observacionais sem ajuste | Linguagem de associação; confundidores; desenho causal |

---
