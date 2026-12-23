# Privacidade — BugQuant (edição educacional)

- **Roda no seu computador** e escuta só em `127.0.0.1` (padrão `http://localhost:8000`).
  Não exponha a porta na internet: a interface não tem login.
- **Sem conta real e sem chaves:** esta edição não aceita chaves de API de corretora, não
  conecta para operar e não envia ordens. Não cole chaves, senhas ou extratos no programa.
- **Seus dados ficam locais:** livros que você adicionar (`livros_financas/`), índice da
  biblioteca (`brain_data/`), diário de operações simuladas (`trades_memory.db`) e
  preferências (`config.json`, sem chaves) são criados na sua máquina e não acompanham o
  repositório. Só adicione livros que você tem direito de usar.
- **Consultas externas:** cotações públicas de cripto (Binance/Bybit via ccxt/HTTP), leitura
  de cotações do MetaTrader 5 local (se você escolher essa fonte), download do modelo de
  embeddings do Hugging Face na primeira execução, biblioteca de gráfico via CDN (unpkg) e
  fontes do Google Fonts. O chat com Ollama, se usado, conversa com o Ollama **local**
  (`localhost:11434`).
- **Nada é recomendação financeira:** sinais, setups e backtests são estudo com dinheiro
  fictício; não prometem lucro nem acerto.
