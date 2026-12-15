# Como usar o ecossistema

## Peças

| Peça | O que faz | Onde vive |
|---|---|---|
| Skill `analise-estatistica-e-comunicacao` | Decide a análise (Portão), roda o motor, diagnostica, relata | Conta do Claude (claude.ai) |
| Skill `relatorio-site-ensaio` | Transforma a análise num site-relatório de página única com botão de PDF | Conta do Claude |
| Motor `agrostat` | Faz as contas, validado contra o R e contra livros-texto | Este repositório, num commit fixado |
| `docs/skill/` | Material de consulta das skills, lido só quando a tarefa pede | Este repositório |
| `site/modelo.html` + `site/montar.py` | Modelo visual do site e montagem num arquivo único | Este repositório |

## Fluxo de um ensaio

1. **Planilha**: uma linha por unidade experimental (vaso, parcela); colunas de tratamento, bloco e respostas; colunas
   numéricas formatadas como número antes de digitar (evita número virando data).
2. **Análise**: num chat novo, anexe a planilha e diga em uma frase como o ensaio foi montado, qual é o controle e para
   onde vai o resultado. Ex.: "Analise esta planilha. DBC com 10 blocos dentro de cada regime hídrico, controle CTRL,
   controle positivo XT. É exploratório." A skill entrega o Plano de Análise e depois o relatório.
3. **Site**: no mesmo chat, "monte o site do relatório". Sai um `index.html` autocontido (para subir em
   `ensaios.agroceleste.com.br` ou outro domínio) e uma pré-visualização publicada.
4. **PDF**: botão "Salvar em PDF" no rodapé do site (ou Ctrl+P); o layout de impressão já esconde navegação e botões.

## Projeto no Claude (opcional)

Um projeto por série de ensaios (ex.: "Canola Pilzer 2026"), com o protocolo, o croqui e a chave-mestra como
conhecimento do projeto. As skills funcionam em qualquer chat; o projeto só guarda o contexto do ensaio.

## Melhoria contínua

- "Pesquise pulos do gato sobre X e incorpore": segue `docs/skill/pesquisa.md` (fontes, critério, destino, licença) e
  registra em `docs/skill/pulos-do-gato.md`.
- "Incorpore isso na skill": vale para uma técnica, um gráfico ou uma correção que surgiu numa análise.
- Cálculo novo entra no motor com teste; orientação entra em `docs/skill/`; o `SKILL.md` principal fica abaixo de
  500 linhas. Cada versão nova do motor gera um commit fixado novo na skill.
