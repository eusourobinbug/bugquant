# BugQuant — pendências antes de publicar (23/12/2026)

Estado: **edição educacional preparada; NÃO divulgar download/instalador ainda.** Staging limpo
a partir de `E:\Claude\analista de finanças`, só por lista de permissão. Nada foi publicado e
nenhum repositório foi criado nesta etapa.

## O que foi mudado nesta cópia (original intacto no PC)

O projeto original tinha **execução em conta real** (pontes ccxt e MetaTrader 5 com
`create_order`/`order_send`, frase de confirmação, chaves de API em memória/variáveis de
ambiente e modo automático). Para a edição pública educacional:

- Pontes de corretora **removidas** de `execution_engine.py`; `enable_live` e `set_keys`
  recusam com mensagem educacional; `is_live` é sempre falso; configuração força
  `broker="paper"`, `live_enabled=False`, `allow_auto_live=False`; nenhuma variável de
  ambiente de chave é lida.
- `app.py`: `/api/keys` e ligar `/api/live` respondem **403 educacional** sem guardar nada.
- Interface: seção de conta real marcada como desativada, campos/botão desabilitados,
  subtítulo "somente paper trading".
- `requirements.txt`: ccxt/MetaTrader5 anotados como **somente leitura de cotações**.
- Verificação: `py_compile` dos 6 módulos ok; busca por `create_order`, `order_send`, frase
  de confirmação e variáveis de chave no staging: **nenhuma ocorrência**.

## Bloqueios para release/download

- [ ] **Teste real de instalação limpa** (Windows, Python 3.12): venv, `pip install`,
      subir em `127.0.0.1`, terminal/backtest/biblioteca com dados fictícios, queda para o
      simulador com selo visível. Hoje só há compilação sintática registrada.
- [ ] Decidir empacotamento (ZIP do código × instalador) e reduzir o peso: PyTorch/modelo de
      embeddings tornam a instalação pesada (~1,5 GB + ~470 MB); avaliar biblioteca opcional.
- [ ] **Gráfico offline:** o HTML carrega Lightweight Charts da CDN unpkg e cita um arquivo
      local de reserva que **não existe** em `static/`. Empacotar com licença/atribuição
      conferidas ou assumir dependência de internet no README.
- [ ] Revisar textos da interface por promessa de lucro/acerto (métricas de backtest precisam
      do aviso "simulado" junto) e conferir os 5 setups com dados conhecidos.
- [ ] Confirmar que fontes de cotação públicas e a leitura via MT5 respeitam os termos dos
      provedores; nenhuma chave de corretora pode voltar sem nova decisão e revisão.
- [ ] Capturas com dados fictícios/simulador identificado; nunca com saldo ou conta real.

## Excluído deste pacote (propositalmente)

- `brain_data/` (índice ChromaDB/SQLite), `trades_memory.db` (+ `-shm`/`-wal`),
  `__pycache__/`, pasta `livros_financas/` (vazia na origem; nenhum livro copiado) e qualquer
  `config.json`/chave — nenhum foi aberto nem copiado.
- Varredura de segredos no staging (23/12/2026): nenhum padrão de token/chave embutida e
  nenhum caminho pessoal no código. As únicas menções a chave são os campos desabilitados e
  as recusas educacionais.

## Repositório sugerido

- Nome: `bugquant` · URL futura: https://github.com/eusourobinbug/bugquant
- Descrição: "BugQuant — laboratório educacional de mercado com paper trading (dinheiro
  fictício), backtests e biblioteca local. Não é recomendação de investimento."
- Tópicos sugeridos: `educacao-financeira`, `paper-trading`, `backtesting`, `python`, `fastapi`
