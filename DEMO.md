# Olist · apresentação do case

## Roteiro de até 90 segundos

1. **Decisão.** Uma equipe tem poucas vagas de revisão por dia. O objetivo é priorizar pedidos em que a equipe ainda pode intervir antes do prazo.
2. **Momento da previsão.** Faço uma segunda avaliação na primeira leitura das 8h pelo menos 48 horas após a aprovação. Uso o tempo até o prazo e os eventos de entrega à transportadora que já estavam registrados. O pedido precisa estar aberto e ter ao menos 24 horas até o prazo.
3. **Comparação.** No replay de julho de 2018, cada política teve 260 revisões no limite diário de 5%. O checkpoint sinalizou 31 pedidos com entrega registrada que acabaram atrasando. A regra por rota sinalizou 23. Isso mede o que foi sinalizado no histórico.
4. **Próximo passo.** Em um piloto, distribuiria aleatoriamente os clientes entre as filas, com o mesmo esforço de revisão e a mesma intervenção. Mediria entregas no prazo, custo de intervenção e, com acompanhamento suficiente, avaliações e recompra.

## Abra a evidência

- [Case no portfólio](https://marcosrampaso.github.io/projects/brazilian_ecommerce.html#delivery-workflow)
- [Simulador com o cenário de 5%](https://marcosrampaso.github.io/projects/brazilian_ecommerce.html#delivery-impact)
- [Tabela das filas](results/delivery-workflow/queue.csv) e [premissas do cenário](results/delivery-workflow/impact.csv)
- [Instruções para reproduzir](README.md#run-locally)

## Se perguntarem sobre recompra

Em uma coorte de 41.741 clientes, 469 voltaram a comprar em 90 dias (1,12%). Em 1.118 vagas hipotéticas de contato no teste cronológico, a regressão logística encontrou 16 compradores que voltaram e a regra por segmento encontrou 15. A diferença é pequena e incerta. Um piloto com controle mediria a recompra adicional atribuível ao contato.
