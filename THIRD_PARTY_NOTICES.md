# Avisos de terceiros — BugQuant

O código próprio do BugQuant é MIT (ver [LICENSE](LICENSE)); nome, personagem, artes e marca
Robin Bug ficam fora dessa licença. Componentes de terceiros mantêm seus próprios direitos:

## Dependências (instaladas via `pip install -r requirements.txt`, não incluídas aqui)

FastAPI, Uvicorn, python-multipart, websockets, httpx, NumPy, pandas, ccxt (somente leitura
de dados públicos nesta edição), MetaTrader5 (somente leitura de cotações do terminal local,
Windows), pypdf, ChromaDB, sentence-transformers e PyTorch — cada um sob sua própria licença,
nas versões fixadas em `requirements.txt`.

## Carregados da internet em tempo de execução (não incluídos aqui)

- **Lightweight Charts** (TradingView), via CDN unpkg — verificar a licença/atribuição exigida
  antes de empacotar offline; o arquivo local de reserva citado no HTML não acompanha o pacote.
- **Fontes** Chakra Petch, Inter e JetBrains Mono via Google Fonts (SIL Open Font License).
- **Modelo de embeddings** `paraphrase-multilingual-MiniLM-L12-v2`, baixado do Hugging Face na
  primeira execução — sujeito à licença do modelo.
- **Ollama** (opcional, instalado por você) e os modelos que você baixar para ele.

## Dados de mercado e livros

Cotações vêm de Binance/Bybit (dados públicos) ou do seu terminal MetaTrader 5; marcas e
dados pertencem aos respectivos donos. **Nenhum livro, dado financeiro pessoal, chave de API
ou banco de dados acompanha este pacote** — a biblioteca começa vazia e só indexa o que você
adicionar localmente.
