# Changelog

Registro de versões da plataforma MinervaMesh. Formato livre, em português,
uma seção por versão, da mais recente para a mais antiga.

## v1.2.5 (07/12/2026)

Estado inicial do botão Executar, pedido na terceira revisão do PR do site do
LabMFA (gustavorabello/labmfa#1, 07/12/2026). Com os parâmetros padrão, texto
e imagens dos dez módulos ficam idênticos aos da v1.2.4.

- **Executar desabilitado no HTML**: o `#run-btn` dos dez módulos já nasce com
  `disabled` e só é liberado em `py:done`, quando o `simulation.py` foi
  inicializado com sucesso. Antes, o botão ficava habilitado enquanto o
  `app.js` esperava o arquivo de idioma (`common.<lang>.json`): um clique
  antes do `py:done` era ignorado, e um clique depois dele rodava com as
  chaves de tradução cruas (`[btn.run]`).
- **Aparência de ocupado desde o início**: antes do primeiro `await`, o botão
  fica esmaecido e com o spinner; o rótulo "Preparando..." entra quando as
  strings carregam. Os casos de falha da v1.2.3 (`core.js` ou `simulation.py`
  bloqueado) continuam com o botão desabilitado e o aviso na área de status.

No mesmo PR, a página e o app passam para `/education/minervamesh/` e
`/education/minervamesh/app/`. A mudança é só no site (configuração do
Pelican e `scripts/sync_minervamesh.sh` do fork); o app não depende do caminho.

## v1.2.4 (06/12/2026)

Validação de entrada pedida na segunda revisão do PR do site do LabMFA
(gustavorabello/labmfa#1, 03/12/2026). Com valor inválido, a página mostra
uma mensagem clara e a simulação não começa. Com valores válidos, texto e
imagens ficam idênticos aos da v1.2.3.

- **Navier-Stokes, passos por quadro**: o campo ganha `min="1"`, e o Python
  rejeita qualquer valor que não seja um inteiro ≥ 1 antes de trocar os botões
  e chamar o solver. Antes, 0 ou −1 deixavam a simulação parada em `0 / 50`,
  repetindo o mesmo quadro. Com 30 por quadro e 50 no total, a simulação
  continua terminando em 50.
- **Equação da onda, CFL**: o Python valida `0 < CFL ≤ 1` antes de calcular
  `dt`. Antes, 1,1 rodava e a solução explodia, e 0 dava "float division by
  zero". 0,8 e 1 continuam funcionando.

## v1.2.3 (28/11/2026)

Correções pedidas pelo orientador na revisão do PR do site do LabMFA
(gustavorabello/labmfa#1). Os casos validados no TCC não mudam: a tag
`v1.0-tcc` segue marcando o estado que gerou as figuras do relatório.

- **Viga, carga pontual**: a força P entra no vetor de forças pelas funções
  de forma de Hermite do elemento que contém o ponto de carga, em vez da
  média nodal de uma gaussiana. A resultante vale P em qualquer malha (antes,
  para P = 1.000 kN na viga de ponte: 1.994,73 kN com 20 elementos e
  223,22 kN com 21) e os deslocamentos nodais coincidem com a solução
  analítica. Os demais carregamentos ficam idênticos.
- **Equação da onda**: o passo inicial inclui o termo de segunda ordem
  (aceleração) e cada quadro é rotulado com o instante do estado desenhado.
  No caso senoidal com CFL = 1 o erro em t = 0,5 s cai de 0,0787 (21 nós)
  para a precisão de máquina; com CFL < 1 a convergência passa de primeira
  para segunda ordem.
- **Navier-Stokes**: o último lote de passos é limitado ao total solicitado
  (50 passos com 30 por quadro paravam em 60). Com total múltiplo dos passos
  por quadro, caso dos padrões da página, o resultado é idêntico.
- **Botão Executar**: liberado em `py:done`, quando o `simulation.py` já
  registrou o clique, e não mais em `py:ready`. Se o PyScript ou o
  `simulation.py` não carregar, a área de status avisa e o botão fica
  desabilitado, em vez de "Preparando..." indefinidamente.
- **Modo embutido**: `data-mm-embedded="href|Nome"` acrescenta à barra um
  link de volta ao site hospedeiro, também no menu. Sem o valor (ou fora do
  modo embutido) nada muda.

## v1.2.2 (06/11/2026)

Miniaturas do menu mais leves, sem mudança de aparência:

- As 30 miniaturas dos cards passam de PNG 480 × 270 para WebP 384 × 216
  (qualidade 80): 566 KB → 151 KB no total. O tile tem cerca de 120 px em
  CSS, então 384 px continua nítido em telas Retina.
- `decoding="async"` nas miniaturas e `content-visibility: auto` nos cards,
  para o navegador pintar só o que está na tela ao rolar.
- `scripts/thumbs_crop.py` passa a gravar WebP; as figuras de exemplo dos
  módulos (`<id>.png`) seguem em PNG.

## v1.2.1 (06/11/2026)

Cards do menu refeitos a pedido do orientador, único ajuste apontado na
avaliação da v1.2.0 (19/10/2026; protótipo no Claude Design, especificação
em `docs/v1.2.1/spec.md`):

- A figura principal de cada card passa a ser o esquema do problema físico
  (domínio, condições de contorno e carregamento), o mesmo da aba Problema do
  módulo; nos casos 1D, a equação governante aparece sob o esquema.
- Abaixo, três miniaturas de resultado em 16:9, só com a área dos eixos:
  os painéis da figura padrão quando o módulo tem vários (Navier-Stokes,
  potencial, viga, vibração) ou três execuções com parâmetros diferentes
  nos demais (`scripts/thumbs.mjs` ganhou `set` por miniatura).
- Descrição do card limitada a duas linhas; grade com três colunas no
  desktop.
- Esquemas da condução permanente MEF e MDF diferenciados: elementos com
  o tamanho `h` num, nós com o estêncil de três pontos no outro.
- Nenhuma alteração nos `simulation.py`; figuras de exemplo regeneradas
  idênticas às anteriores.

## v1.2.0 (17/10/2026)

Repaginação da interface (protótipo aprovado pelo autor no Claude Design;
especificação em `docs/v1.2.0/spec.md`):

- Menu em galeria: card por simulação com miniatura real do resultado,
  badges de método, dimensão e regime, e chips de filtro; marca MinervaMesh
  própria (o logo da Poli saiu; a afiliação vai no rodapé).
- Página de simulação com o resultado como foco: faixa com a equação
  governante e o esquema do domínio sempre visível; enunciado completo na
  coluna larga, num seletor Resultado | Problema; código-fonte em popup com
  números de linha; figura em largura total com a validação embaixo.
- Saída de exemplo (parâmetros padrão) antes do primeiro Run, no lugar da
  área vazia.
- Tema claro e escuro (botão no cabeçalho, segue o sistema por padrão) e
  tipografia IBM Plex; tokens de cor em variáveis CSS.
- Celular: resultado antes dos parâmetros, barra do Run fixa no rodapé da
  janela, equações com rolagem própria; nenhuma página rola na horizontal.
- Modo embutido (`data-mm-embedded`) para a hospedagem no site do LabMFA.
- `simulation.py` exibidos ao aluno mais enxutos: o bloco repetido de i18n e
  progresso (15 linhas por módulo) virou `assets/mmcommon.py`; no transiente
  1D, dois comentários duplicados saíram e três enganosos foram corrigidos.
  Os comentários que explicam os passos do método ficaram. Nenhuma linha
  numérica mudou (AST idêntica, `scripts/ast-check.py`).
- Resultados numéricos inalterados em relação à v1.1.0 (texto das métricas
  idêntico nos 10 módulos; verificação em `docs/v1.2.0/aceite.md`).
- Ferramentas: `scripts/shots.mjs` (capturas), `scripts/thumbs.mjs`
  (miniaturas), `scripts/probe.mjs` (sonda de estados), `scripts/ast-check.py`.

## v1.1.0 (17/10/2026)

Melhorias para a hospedagem no site do LabMFA:

- Interface bilíngue (inglês padrão, português a um clique).
- Indicador de progresso na carga inicial e nas simulações com marcha no tempo.
- Descrição padronizada de cada problema: equação, domínio, condições de
  contorno e inicial, método numérico e solução de referência, com esquema do
  domínio em SVG (um por cenário nos módulos de escoamento).
- Rótulos dos parâmetros com símbolo e unidade, iguais aos das equações.
- Gráfico interativo do Matplotlib (zoom, pan, exportação) nos seis módulos
  de solução única.
- Páginas homogeneizadas (cabeçalho, modais, ícones, larguras, ids) com a
  camada compartilhada em `assets/app.js`.
- Navier-Stokes abre na cavidade (Re = 100) com preset de validação Ghia et
  al. (1982).
- `plotly` removido das dependências do transiente 2D (carga ~10 MB menor).
- Resultados numéricos inalterados em relação à v1.0.0 (verificação em
  `docs/v1.1.0/aceite.md`).

## v1.0.0 (06/10/2026)

Preparação para produção: Tailwind compilado localmente, hashes SRI nos
scripts de CDN, rodapé com autoria e licença, gerador de malha fora do menu.
Tag `v1.0.0`; espelho em `gh-pages`.

## v1.0-tcc (set/2026)

Estado da plataforma que gerou as figuras do relatório do TCC
(`lgsfarias/tcc-minervamesh`).
