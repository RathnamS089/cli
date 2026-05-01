import os
import json
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.live import Live
from rich.spinner import Spinner
from rich.markdown import Markdown
from groq import Groq
from dotenv import load_dotenv

# Import from your existing RAG setup
from rag_pipeline import build_rag_system

# Initialization
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
console = Console()

def triage_logic(issue, company=''):
    """Analyzes keywords to catch critical issues before AI processing."""
    red_flags = {
        "visa": ["refund", "fraud", "dispute", "ban", "unauthorized", "theft", "stolen", "charge", "bloqueada"],
        "hackerrank": ["score", "plagiarism", "cheating", "reset", "test issue", "mock interview", "money"],
        "claude": ["access lost", "billing", "api error", "safety", "data use", "account locked"]
    }
    clean_text = str(issue).lower().strip()
    company = str(company).lower().strip()
    
    if company in red_flags:
        for flag in red_flags[company]:
            if flag in clean_text:
                return "ESCALATE", f"Sensitive keyword '{flag}' detected."
    
    universal_flags = ["theft", "money", "hack", "urgent", "bloqueada"]
    for u_flag in universal_flags:
        if u_flag in clean_text:
            return "ESCALATE", f"Universal red flag '{u_flag}' detected."
            
    return "REPLY", "Standard query. Safe to use support documentation."

def get_ai_response(user_query, context, company, triage_action, triage_reason):
    """
    Hyper-strict JSON prompt. Forces the LLM to output the exact 5-column schema 
    required by the hackathon judges.
    """
    system_prompt = (
        f"You are a strict Data Extraction and Support Agent for {company.capitalize()}. "
        "You MUST output valid JSON only. No markdown formatting around the JSON, just the raw JSON object.\n\n"
        "You must synthesize an answer based ONLY on the provided DATABASE CONTEXT. Do NOT hallucinate.\n\n"
        "Your JSON MUST contain exactly these 5 keys:\n"
        "1. 'status': Must be strictly 'replied' or 'escalated'. (If the initial triage says ESCALATE, or if context is missing, set to 'escalated').\n"
        "2. 'product_area': A short category for the issue (e.g., 'billing', 'technical_support', 'account_access', 'general').\n"
        "3. 'response': Your grounded answer. If escalating, write a brief escalation message.\n"
        "4. 'justification': A brief, 1-sentence explanation of why you chose this status.\n"
        "5. 'request_type': Must be strictly one of: 'product_issue', 'feature_request', 'bug', or 'invalid'."
    )
    
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"DATABASE CONTEXT:\n{context}\n\nUSER QUERY: {user_query}\n\nINITIAL TRIAGE FLAG: {triage_action} ({triage_reason})"}
            ],
            temperature=0.0, # Zero creativity to prevent hallucinations
            response_format={"type": "json_object"} # Forces Groq to return guaranteed JSON
        )
        
        # Parse the JSON returned by the LLM
        return json.loads(completion.choices[0].message.content)
        
    except Exception as e:
        # Fallback if the API crashes, ensuring the CSV doesn't break
        return {
            "status": "escalated",
            "product_area": "system_error",
            "response": f"⚠️ System failure: {str(e)}",
            "justification": "API or Parsing error occurred.",
            "request_type": "invalid"
        }

def run_triage_agent():
    """Batch processing mode for generating the official output.csv."""
    console.print("[bold yellow]🚀 Initializing Batch Processor...[/bold yellow]")
    vector_db = build_rag_system()
    if vector_db is None:
        console.print("[red]❌ System failed to initialize. Check your DB.[/red]")
        return

    # Read the input CSV (go up one directory since we're in /code)
    file_path = os.path.join('..', 'support_tickets', 'support_tickets.csv')
    try:
        df = pd.read_csv(file_path)
        df.fillna("", inplace=True) # Destroy all 'nan' parsing errors
    except FileNotFoundError:
        console.print(f"[red]❌ Could not find {file_path}[/red]")
        return

    final_results = []
    
    with Live(Spinner("dots", text="[dim]Processing & Formatting JSON tickets...[/dim]"), transient=True):
        for index, row in df.iterrows():
            company_raw = row['Company']
            company = str(company_raw).strip() if company_raw != "" else "Unknown"
            issue = str(row['Issue']).strip()
            
            # 1. Run our keyword triage
            action, reason = triage_logic(issue, company)
            
            # 2. Run the secure Metadata RAG Search
            if company != "Unknown":
                search_filter = {"company": company.lower()}
                docs = vector_db.similarity_search(issue, k=6, filter=search_filter)
            else:
                docs = []
                action, reason = "ESCALATE", "Unknown company. Cannot retrieve secure docs."
                
            context = "\n".join([d.page_content for d in docs])
            
            # 3. Ask Groq to format everything into the official JSON schema
            ticket_data = get_ai_response(issue, context, company, action, reason)
            final_results.append(ticket_data)

    # Convert the list of JSON dictionaries straight into a Pandas DataFrame
    output_df = pd.DataFrame(final_results)
    
    # Ensure the output directory exists (in parent directory)
    output_dir = os.path.join('..', 'support_tickets')
    os.makedirs(output_dir, exist_ok=True)
    
    # Save directly to the required hackathon path
    output_path = os.path.join(output_dir, 'output.csv')
    output_df.to_csv(output_path, index=False)
    
    console.print(f"[bold green]✅ Success! Data perfectly formatted and saved to '{output_path}'[/bold green]")

def interactive_chat_mode():
    """Live Terminal Mode for testing."""
    # (Leaving this mostly unchanged for your live demo purposes, 
    # but it now uses the JSON formatting under the hood to show off the schema!)
    console.clear()
    console.print(Panel.fit(
        "[bold white]●[/bold white] [bold]TRIAGE_AGENT_V2[/bold] [dim]SYSTEM_ACTIVE[/dim]\n"
        "[dim]FIREWALL: STRICT METADATA ENABLED | SCHEMA: JSON ENFORCED[/dim]",
        border_style="white", padding=(1, 5)
    ))

    vector_db = build_rag_system()
    if vector_db is None: return

    while True:
        user_input = console.input("\n[bold]➜ QUERY[/bold] [dim]_[/dim] ")
        if user_input.lower() in ['exit', 'quit', 'bye']: break
        
        company = "Unknown" 
        low_input = user_input.lower()
        if "visa" in low_input: company = "Visa"
        elif "claude" in low_input: company = "Claude"
        elif "hackerrank" in low_input: company = "HackerRank"

        with Live(Spinner("dots", text="[dim]GENERATING JSON...[/dim]"), transient=True):
            action, reason = triage_logic(user_input, company)
            
            if company != "Unknown":
                search_filter = {"company": company.lower()}
                docs = vector_db.similarity_search(user_input, k=6, filter=search_filter)
                context = "\n".join([d.page_content for d in docs])
                
                # Get the JSON response
                result = get_ai_response(user_input, context, company, action, reason)
                
                # Format it nicely for the terminal
                display_text = (
                    f"**Status:** {result['status'].upper()}\n"
                    f"**Area:** {result['product_area']}\n"
                    f"**Type:** {result['request_type']}\n\n"
                    f"{result['response']}\n\n"
                    f"*Justification: {result['justification']}*"
                )
            else:
                display_text = "⚠️ Please specify which company (Visa, Claude, or HackerRank)."

        console.print(Panel(
            Markdown(display_text),
            title=f"[bold blue]RESPONSE[/bold blue] [dim]({company})[/dim]",
            title_align="left", border_style="dim", padding=(1, 2)
        ))

if __name__ == "__main__":
    console.print("\n[bold blue]SYSTEM BOOT[/bold blue]")
    print("1. Run Batch Process (Generate Hackathon 'output.csv')")
    print("2. Run Interactive CLI")
    choice = input("\nSelect mode (1 or 2): ")
    if choice == "1": run_triage_agent()
    elif choice == "2": interactive_chat_mode()