"""LangGraph AI Agent powered by Google Gemini with RAG and ticket-creation tools."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from pprint import pprint


from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

from app.rag import search_docs

TICKETS_FILE = Path("data/tickets.json")
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")

SYSTEM_PROMPT = (
    "You are a helpful AI Knowledge & Support Agent. "
    "Always search the knowledge base first using `search_knowledge_base` before answering product or policy questions. "
    "If the answer is not in the knowledge base or the user asks to report an issue, "
    "offer to create a support ticket (or create one using `create_support_ticket` if they provided their email and issue)."
)


@tool
def search_knowledge_base(query: str) -> str:
    """Search the company knowledge base (RAG) for answers to user questions."""
    return search_docs(query)


@tool
def create_support_ticket(issue_summary: str, user_email: str) -> str:
    """Create a support ticket in JSON when the knowledge base cannot answer the issue."""
    TICKETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tickets = load_tickets()
    ticket = {
        "id": len(tickets) + 1,
        "issue_summary": issue_summary,
        "user_email": user_email,
        "status": "open",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    tickets.append(ticket)
    TICKETS_FILE.write_text(json.dumps(tickets, indent=2), encoding="utf-8")
    return f"Created support ticket #{ticket['id']} for {user_email}."


def load_tickets() -> list[dict]:
    """Read all saved support tickets from disk."""
    if not TICKETS_FILE.exists():
        return []
    return json.loads(TICKETS_FILE.read_text(encoding="utf-8"))


def run_agent(question: str) -> dict:
    """Run the LangGraph ReAct agent on a user question and return answer + tools used."""
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL)
    tools = [search_knowledge_base, create_support_ticket]
    agent = create_react_agent(model=llm, tools=tools)

    result = agent.invoke(
        {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=question),
            ]
        }
    )

    messages = result["messages"]
    pprint(messages)
    final_answer = messages[-1].content
    # Gemini may return content as a list of blocks; normalize to plain text.
    if isinstance(final_answer, list):
        final_answer = " ".join(
            block.get("text", "") for block in final_answer if isinstance(block, dict)
        ).strip()

    tools_used = []
    for msg in messages:
        for call in getattr(msg, "tool_calls", []) or []:
            tools_used.append(call["name"])

    return {"answer": final_answer, "tools_used": tools_used}
