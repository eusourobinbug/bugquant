# BugQuant — laboratório educacional de mercado 📊

🎭 O Robin Bug cria. 🤖 O Bugzinho explica. 💻 Você usa de graça.

## 🎭 O Bug apresenta

Cúmplice, criei o **BugQuant**: um laboratório que roda **no seu computador** para estudar o
mercado sem colocar um centavo em risco — gráficos, indicadores, sinais de estudo, backtests
e uma biblioteca que responde com base nos **seus** livros de finanças.

Meu plano maligno? Você não pagar nada — e também não perder nada aprendendo. 😂

> ⚠️ **Edição educacional, somente paper trading (dinheiro fictício).**
> Esta versão **não conecta em corretora, não aceita chaves de API e não envia ordens reais**
> — a execução em conta real foi removida do código desta edição. Sinais, setups e resultados
> de backtest são material de estudo: **não são recomendação de investimento, não prometem
> lucro nem acerto**, e resultado passado (ainda mais simulado) não garante resultado futuro.
> Investir de verdade envolve risco de perda; quem decide é você, com estudo e, se preciso,
> ajuda de um profissional habilitado.
>
> 🚧 **Em preparação — ainda não há download/instalador.** O código-fonte está aqui para estudo;
> quando houver uma versão empacotada para baixar, o link entra aqui, no topo desta página.

## 🤖 O Bugzinho explica — como vai funcionar

> Aprendi uma coisa! Vem que eu te mostro. — Bugzinho

1. Instale o **Python 3.12** (ou 3.11) e as dependências (passo a passo abaixo).
2. Rode `python app.py` e abra **http://localhost:8000** no navegador. O servidor escuta só
   em `127.0.0.1`: outros computadores da rede não acessam. Não exponha a porta na internet.
3. No **Terminal Ao Vivo**, escolha a fonte de cotações (cripto pública, MetaTrader 5 só para
   **ler** cotações do terminal local, ou o simulador) e estude indicadores e setups.
   Se a fonte real falhar, ele cai para o **simulador** e avisa com selo na tela — nunca
   estude como se dado simulado fosse mercado de verdade.
4. A "boleta" opera só a **carteira virtual**, com travas de risco (stop obrigatório, limite
   de perda diária simulada, máximo de operações por dia).
5. No **Backtesting**, teste os setups no passado e veja taxa de acerto, fator de lucro e
   drawdown **simulados**, com taxas e slippage estimados.
6. Na **Biblioteca & Cérebro**, arraste seus PDFs/EPUBs/TXTs de finanças: eles ficam no seu
   computador e as respostas citam título e página. Sem livros, essa parte fica vazia —
   nenhum livro acompanha o programa.

## O que ele faz (e o que não faz)

- ✅ Indicadores (EMA, VWAP, RSI, MACD, ATR, Bollinger), padrões de candle e 5 setups de estudo.
- ✅ Paper trading com travas de risco e diário de operações simuladas.
- ✅ Backtests e aprendizado de pesos dos setups a partir do histórico **simulado**.
- ✅ Biblioteca local (RAG offline) dos seus livros; chat opcional com Ollama local.
- ❌ **Não** envia ordens, **não** guarda chaves de corretora, **não** recomenda investimento,
  **não** promete lucro, acerto ou "sinal garantido".

## Instalação para estudo (Windows 11, PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

As dependências são pesadas (~1,5 GB por causa do PyTorch, usado nos embeddings dos livros) e
na primeira execução o modelo de embeddings (~470 MB) é baixado do Hugging Face. O gráfico usa
a biblioteca Lightweight Charts via CDN (unpkg) e fontes do Google Fonts; sem internet, a
interface pode ficar sem gráfico. Detalhes e pendências em [docs/PENDENCIAS.md](docs/PENDENCIAS.md).

Pastas criadas na primeira execução, só no seu computador: `livros_financas/` (seus livros),
`brain_data/` (índice), `trades_memory.db` (diário simulado) e `config.json` (preferências,
sem chaves). Nada disso acompanha este repositório.

## Privacidade, licença e marca

- [PRIVACY.md](PRIVACY.md) — o que fica no seu computador e o que consulta a internet.
- Código sob [licença MIT](LICENSE). Nome, personagem, artes e marca **Robin Bug** não são
  liberados por essa licença para uso como marca de terceiros.
- Bibliotecas e serviços de terceiros: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Problemas e sugestões

Achou um erro ou tem uma ideia? Abra uma conversa na aba **Issues** — **sem enviar chaves de
API, extratos, saldos ou dados financeiros pessoais**, por favor.

🌎 Vamos fazer do mundo um BUG melhor!
