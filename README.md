
#  Multi-Domain AI Support Agent

**HackerRank Orchestrate Hackathon Submission**

A highly secure, hallucination-free Retrieval-Augmented Generation (RAG) pipeline designed to autonomously triage and resolve customer support tickets across three distinct enterprise domains: **Visa, Claude, and HackerRank**. 

## Key Engineering Innovations

During development, standard RAG implementations faced two critical issues: **semantic crossover** (answering a Visa question with Claude documentation) and **LLM hallucinations** (making up features when documentation was missing). This architecture solves both:

1. **The Metadata Firewall **
   Instead of dumping all knowledge base files into a single vector space, the indexing script (`rag_pipeline.py`) forcefully wipes the ChromaDB and re-indexes every document with strict metadata tags (e.g., `{"company": "hackerrank"}`). During generation, the retrieval logic applies a strict company filter, making cross-company data leakage physically impossible.

2. **Zero-Temperature Anti-Hallucination Guardrails **
   The inference engine uses Groq's API running `llama-3.1-8b-instant` with the temperature locked to `0.0`. The system prompt strictly dictates that if a factual answer is not found in the retrieved context window (`k=6`), the agent must gracefully fail and escalate. 

3. **Strict JSON Schema Enforcement 📊**
   Using Groq's native `json_object` mode, the agent guarantees that the output strictly adheres to the hackathon's required 5-column evaluation schema (`status`, `product_area`, `response`, `justification`, `request_type`).

4. **Edge-Case Triage & Data Sanitization 🧹**
   Universal "red flags" (e.g., *fraud, hack, money*) trigger an instant bypass of the LLM, escalating directly to human review. Additionally, Pandas preprocessing (`df.fillna("")`) ensures that null CSV fields do not break the vector similarity search.

## Repository Structure

```text
 repo-root/
│
├── code/                      # Python source code
│   ├── triage_run.py             # Main inference, triage, and CLI agent
│   └── rag_pipeline.py           # Vector DB builder & embedding logic
│   |___auto_scrapper.py
├──  support_tickets/           
│   ├── support_tickets.csv       # Input batch file
│   └── output.csv              # Final 5-column JSON/CSV generated output
│
├── knowledge_base/            # Source documents
│   ├── claude_support.txt
│   ├── hackerrank_support.txt
│   └── visa_support.txt
│
├── log.txt                       # AI chat transcript for AI Fluency grading
├── requirements.txt              # Dependency list
└── README.md                     
```

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd <your-repo-name>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: The embedding model `all-MiniLM-L6-v2` runs locally and is highly optimized for Apple Silicon / M-series chips).*

3. **Set up Environment Variables:**
   Create a `.env` file in the root directory and add your Groq API key:
   ```text
   GROQ_API_KEY=gsk_your_api_key_here
   ```

## Usage

Run the main agent script from the root directory:

```bash
python3 code/triage_run.py
```

You will be presented with a beautifully styled terminal interface (powered by `Rich`) with two modes:

* **Mode 1: Batch Process (Generate Output CSV)**
  Reads `support_tickets.csv`, runs the triage logic, retrieves secure context via ChromaDB, generates strict JSON responses, and outputs the final hackathon-ready `support_tickets/output.csv`.
* **Mode 2: Interactive CLI**
  A live, Nothing-inspired terminal chat interface where you can query the agent in real-time to test the metadata firewall and anti-hallucination guardrails.

## Tech Stack
* **Language:** Python 3.10+
* **LLM Engine:** Groq API (`llama-3.1-8b-instant`)
* **Vector Store:** LangChain ChromaDB
* **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)
* **Data Processing:** Pandas
* **Terminal UI:** Rich
```
