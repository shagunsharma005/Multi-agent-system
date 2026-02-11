# Multi-Agent System

A sophisticated multi-agent system built with **LangGraph**, **LangChain**, and **Model Context Protocol (MCP)** that orchestrates specialized agents for web scraping and mathematical computations.

## 🌟 Features

- **Intelligent Supervisor Agent**: Routes queries to appropriate specialized agents using LLM-based reasoning
- **Web Scrapper Agent**: Powered by Bright Data MCP for web data extraction, search, and scraping
- **Math Agent**: Custom MCP server with 19+ mathematical tools for complex calculations
- **Token Optimization**: Separate input/output token limits with comprehensive tracking
- **Professional UI**: Dark-themed trace logger with Timeline and Trace Tree views
- **Tool Call Tracking**: Detailed visibility into which tools each agent invokes

## 🏗️ Architecture

```
┌─────────────┐
│  Supervisor │ ─── Routes queries based on intent
└──────┬──────┘
       │
       ├──────────────┬──────────────┐
       ▼              ▼              ▼
┌──────────┐   ┌──────────┐   ┌──────────┐
│ Scrapper │   │   Math   │   │Synthesize│
│  Agent   │   │  Agent   │   │          │
└─────┬────┘   └─────┬────┘   └─────┬────┘
      │              │              │
      ▼              ▼              ▼
[Bright Data]  [Math MCP]    [Final Answer]
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+ (for Bright Data MCP)
- Groq API Key
- Bright Data API Token

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/Multi-agent-system.git
   cd Multi-agent-system
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   
   Create a `.env` file in the root directory:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   BRIGHT_DATA_API_TOKEN=your_bright_data_token_here
   GROQ_MODEL=llama-3.3-70b-versatile
   MAX_INPUT_TOKENS=2000
   MAX_OUTPUT_TOKENS=1000
   SERVER_PORT=3000
   ```

4. **Run the server**
   ```bash
   python main.py
   ```

5. **Open the UI**
   
   Navigate to `http://localhost:3000` in your browser

## 📦 Project Structure

```
Multi-agent-system/
│
├── agents/
│   ├── supervisor.py        # Orchestrator with routing logic
│   ├── scrapper_agent.py    # Web scraping agent
│   └── math_agent.py         # Mathematical computation agent
│
├── config/
│   └── settings.py          # Configuration management
│
├── mcp_servers/
│   └── math_server.py       # Custom Math MCP server (19 tools)
│
├── static/
│   └── index.html           # Trace Logger UI
│
├── main.py                  # FastAPI server & MCP orchestration
├── requirements.txt         # Python dependencies
├── .env                     # Environment variables (create this)
└── README.md                # This file
```

## 🔧 Configuration

### Token Limits

Customize token usage in `.env`:
- `MAX_INPUT_TOKENS`: Maximum input tokens per request (default: 2000)
- `MAX_OUTPUT_TOKENS`: Maximum output tokens per request (default: 1000)

### Port Configuration

Change the server port:
```env
SERVER_PORT=3001
```

## 🧪 Example Queries

### Math Operations
```
solve 2+3+4+5
Convert 56751 seconds into minutes and hours
Calculate the average of 10, 20, 30, 40, 50
```

### Web Scraping
```
Get the current price of Bitcoin
Search for latest news about AI
Scrape the homepage of example.com
```

### Combined Operations
```
Get daily temperatures for past 7 days in New Delhi and compute weekly average
Find top 5 tech companies and calculate average market cap
```

## 🛠️ Tech Stack

- **FastAPI**: Web server and API framework
- **LangGraph**: Agent workflow orchestration
- **LangChain**: LLM integration and tool management
- **Groq**: High-performance LLM inference (llama-3.3-70b)
- **MCP (Model Context Protocol)**: Standardized tool/server communication
- **Bright Data MCP**: Professional web scraping infrastructure
- **FastMCP**: Custom Python-based MCP server framework

## 📊 Trace Logger UI

The UI provides comprehensive observability:

- **Trace Tree**: Hierarchical view of agent execution flow
- **Timeline**: Chronological event sequence with timestamps
- **Token Usage**: Separate input/output token tracking
- **Tool Calls**: Detailed visibility of which tools were invoked
- **Execution Time**: Per-step and total timing metrics

## 🔐 Security Notes

- **Never commit `.env`** - It contains sensitive API keys
- The `.gitignore` file is configured to exclude sensitive files
- Rotate API keys regularly
- Use environment-specific configurations for production

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- Built with [LangGraph](https://github.com/langchain-ai/langgraph) and [LangChain](https://github.com/langchain-ai/langchain)
- Powered by [Groq](https://groq.com/) for ultra-fast LLM inference
- Web scraping via [Bright Data MCP](https://www.npmjs.com/package/@brightdata/mcp)
- Custom Math MCP using [FastMCP](https://github.com/jlowin/fastmcp)

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

**Built with ❤️ using LangGraph, LangChain, and MCP**
