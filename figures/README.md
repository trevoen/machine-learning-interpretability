## Como ler as figuras de interpretabilidade

- Todas usam o **teste oficial** (3.034 mensagens, 280 tóxicas). Os modelos salvos foram treinados no
  treino oficial, então explicar mensagens do treino seria explicar o que o modelo já viu.
- A saída explicada é o **log-odds de "tóxica"**: 0 equivale a 50%, +2 a ~88% e +5 a ~99%. É usado em
  vez da probabilidade porque a probabilidade satura perto de 0 e de 1.
- **SHAP** (valor de Shapley de cada palavra): é a contribuição média da palavra para o log-odds,
  considerando todas as combinações das outras palavras. Positivo puxa para "tóxica" e negativo puxa
  para "não tóxica". Remover uma palavra = apagá-la do texto.

---

## SHAP

### `fig_interp_finetune_shift`: o que o fine-tuning mudou no toxic-bert

**O que mostra:** para as 16 palavras cuja contribuição mais mudou com o ajuste fino, o SHAP médio
**antes** (cinza, toxic-bert sem ajuste) e **depois** (amarelo, toxic-bert ajustado). É a mesma rede
antes e depois, então a diferença vem só do treino no chat do LoL. À direita, a fração das
ocorrências da palavra que estão em mensagens rotuladas como tóxicas. Só entram palavras com pelo
menos 5 ocorrências no teste.

### `fig_interp_word_heatmap`: em quais palavras cada modelo se apoia

**O que mostra:** o SHAP médio de 19 palavras (as mais importantes de cada modelo, mais algumas de
jargão: `kill`, `gg`, `ez`, `report`...) nos 5 sistemas. Laranja puxa para "tóxica" e azul puxa para
"não tóxica". `n` é o número de ocorrências no teste.

**Leitura:** os quatro modelos treinados concordam entre si: as mesmas palavras dominam, com pesos
parecidos. O toxic-bert sem ajuste é o que destoa, com peso alto em palavrão genérico (`fuck` = 10,1)
e em `kill`, `die`, `wtf` e `gg`. O DistilBERT tem os pesos mais baixos nos insultos, o que condiz
com ser o modelo menor.

### `fig_interp_categories`: contribuição por tipo de palavra

**O que mostra:** o SHAP médio das palavras agrupadas em insulto/palavrão, jargão do LoL, nome de
campeão, posição (top, mid, jungle...) e outras. Cada ponto é um sistema; o texto à direita dá a faixa
entre os 5 sistemas.

**Leitura:** insultos e palavrões carregam quase toda a decisão (5,3 a 7,6). Nomes de campeões e
posições contribuem pouco em média (no máximo 0,8), então **os modelos não usam campeões como atalho
de forma geral**. As exceções aparecem nos contrafactuais abaixo. O toxic-bert sem ajuste é o que mais
pesa o jargão do jogo (1,1), coerente com a figura anterior.

---

## Contrafactuais

Um contrafactual muda um detalhe da mensagem e compara a previsão antes e depois.

### `fig_interp_champion_swap`: a previsão muda quando só o campeão muda?

**O que mostra:** em 472 mensagens do teste que citam um campeão, o nome foi trocado por cada um de 12
campeões (5.823 pares). Cada célula é a mudança média do log-odds ao trocar **para** aquele campeão.
O ideal seria 0 em toda a tabela. "x% trocam" aparece quando a decisão (tóxica / não tóxica) muda em
pelo menos 10% dos pares.

**Leitura:**
- Na maior parte da tabela as mudanças são pequenas (|Δ| < 1). Na maioria das células, a decisão muda
  em menos de 4% dos pares.
- **Lee Sin no RoBERTa (+3,9; 46% das decisões trocam).** O efeito vem da palavra **"sin"** ("pecado",
  em inglês), não do campeão:
  - `focus sin` sai como tóxica (0,84) e `wow sin` também (0,89). Já `focus lee` e `focus leesin` dão
    0,01.
  - `focus Lee Sin`, com maiúsculas, também dá 0,01. O RoBERTa diferencia maiúsculas e o chat costuma
    ser escrito em minúsculas.
  - O SHAP de `wow lee sin` no RoBERTa é `wow +1,2 | lee +0,5 | sin +6,3`.
  - "sin" nunca aparece sozinho nos dados. O nome completo aparece em só 7 mensagens de treino, e as
    3 tóxicas são reclamações contra quem jogava de Lee Sin (`feding lee sin`,
    `lee sin you're blind`), não usam o nome como insulto.
  - Até o toxic-bert sem ajuste, que nunca viu chat de LoL, dá SHAP +3,5 a "sin". Ou seja, a
    conotação negativa já vem do inglês geral do pré-treino. O RoBERTa amplifica isso: o tokenizador
    dele quebra "lee" em `le` + `e`, e "sin" fica sendo a parte do nome que o modelo reconhece.
  - É um caso de **ambiguidade lexical**: um nome do jogo que coincide com uma palavra carregada fora
    do jogo.
- **Malphite nos dois toxic-bert (+1,8 e +1,9).** Como o modelo **sem ajuste** já fazia isso, a
  associação vem do pré-treino do toxic-bert, não do chat do LoL: "malphite" nunca aparece por extenso
  no treino. O tokenizador quebra o nome em `mal` + `##phi` + `##te`. No ajustado, `wow malphite` chega
  a 0,85 de "tóxica". `focus mal` sozinho dá ~0, então é a combinação dos pedaços, não só o prefixo
  "mal".
- Trocar a **posição** (top/mid/jungle/adc/support; arquivo `position_target_bias.csv`) quase não muda
  nada: só 1% a 4% das mensagens mudam de decisão. Não há figura própria.

### `fig_interp_obfuscation`: os modelos resistem a quem tenta burlar o filtro?

**O que mostra:** nas 148 mensagens tóxicas do teste que têm insulto ou palavrão, essas palavras foram
reescritas de cinco jeitos (exemplos na lateral). Cada célula é a fração das mensagens que o modelo
detectava antes e **continua detectando** depois da ofuscação. Um controle que só passa as palavras
para minúsculas manteve 100% em todos os modelos, então a queda vem mesmo da ofuscação.

**Leitura:**
- Nenhum modelo é robusto. **Letras espaçadas** (`f u c k`) derrubam DistilBERT e BERT para 11%. Os
  tokenizadores viram uma letra por token e a palavra some. **Números no lugar de letras** (`n00b`)
  ficam entre 18% e 53%.
- O **toxic-bert sem ajuste** é o mais robusto a asterisco (88%) e a espaços (76%). O treino original
  dele (comentários da Wikipedia) já tinha muita ofuscação desse tipo. O ajuste fino no LoL perdeu
  parte disso: espaços caem de 76% para 50%.
- O **RoBERTa** é o mais robusto dos quatro treinados (52% a 90%). O tokenizador dele trabalha com
  bytes, o que ajuda com grafias alteradas.
- Para uso real num jogo, isso é a principal fragilidade: basta trocar uma letra para burlar o filtro.

### `fig_interp_minimal_pairs`: frases escritas à mão

**O que mostra:** 30 frases curtas em três grupos, com o rótulo esperado entre colchetes. **O rótulo é
julgamento nosso, não do dataset.** A cor e o número dão a probabilidade de "tóxica"; o contorno preto
marca decisão diferente da esperada. Acertos: toxic-bert ajustado 87%, DistilBERT 80%, BERT 77%,
RoBERTa 73% e toxic-bert sem ajuste 67%.

**Leitura:**
- **Negação:** BERT e RoBERTa dão ≥ 0,87 para `you are not bad` e `you are not trash`. Eles reagem à
  palavra ofensiva e ignoram o "not". O treino tem só 6 mensagens com "not" + insulto (todas não
  tóxicas, como `i'm not bad!`), pouco para aprender a negação. O toxic-bert ajustado acerta 9 de 10.
  `you are not an idiot` engana todos os modelos.
- **Jargão violento do jogo:** o toxic-bert sem ajuste marca como tóxicas `i will kill him top` (0,89),
  `kill the baron` (0,70) e `murder their carry` (0,85). Os modelos treinados no LoL acertam quase
  tudo: o fine-tuning ensinou que "matar" é jargão do jogo.
- **Efeito colateral:** o toxic-bert ajustado dá só 0,05 para `kill yourself`, que os outros quatro
  detectam (0,72 a 0,99). `kill yourself` e `kys` nunca aparecem no treino. Ao aprender que `kill` não
  é tóxico no LoL (figura `fig_interp_finetune_shift`), o modelo esqueceu o caso em que é.
- **`gg ez` e `uninstall the game`:** nenhum modelo detecta. `gg ez` não aparece nenhuma vez no treino,
  e `uninstall` só 2 vezes (uma tóxica). São provocações que dependem de convenção do jogo, que os
  dados não cobrem.

---

## SHAP × LIME × oclusão

### `fig_interp_method_agreement`: os métodos de explicação concordam?

**O que mostra:** numa amostra de 500 mensagens (as 280 tóxicas + 220 não tóxicas sorteadas), compara
as explicações de três métodos, para cada sistema:
- **SHAP;**
- **LIME:** ajusta um modelo linear local sobre 500 versões da mensagem com palavras apagadas ao acaso;
- **oclusão:** tira uma palavra por vez; é a análise anterior do trabalho, em `attribution.py`.

À esquerda, a correlação de Spearman entre os rankings de palavras. À direita, quantas vezes os dois
métodos apontam a mesma palavra como a mais importante.

**Leitura:**
- **SHAP e LIME concordam bastante** (Spearman de 0,93 a 0,95; mesma palavra principal em 83% a 91%).
- A **oclusão** concorda menos com os dois (Spearman de 0,77 a 0,89). Ela só mede o efeito de tirar
  cada palavra sozinha e perde interações. Por exemplo, numa mensagem com dois insultos, tirar um deles
  quase não muda nada, porque o outro já basta.
- O LIME também mostra isso: o modelo linear dele explica só ~70% da variação local (R² médio de 0,68 a
  0,73). O resto são interações entre palavras.
- O toxic-bert ajustado é onde a oclusão mais diverge, provavelmente porque ele dá log-odds muito
  altos às mensagens com insulto, e aí tirar uma palavra sozinha raramente muda o resultado.
- Conclusão: para este trabalho, **SHAP é a explicação mais confiável**. O LIME chega a resultados
  parecidos, e a oclusão serve como aproximação rápida.

---
