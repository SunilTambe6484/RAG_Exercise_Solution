# -*- coding: utf-8 -*-
"""
Module 6 Solutions: Agentic RAG
===============================

Solutions for all exercises in exercises.md
"""

import os
import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / '.env')

# ============================================================================
# Setup: Load tools and agent
# ============================================================================
print("Setting up agent...")


class SupportTicketToolsEnhanced:
    """Enhanced tools with better error handling and small-patch extensions."""
    
    def __init__(self, tickets_path: str = None):
        if tickets_path is None:
            project_root = Path(__file__).resolve().parents[2]
            tickets_path = str(project_root / 'data' / 'synthetic_tickets.json')
        # Load canonical ticket dataset once at startup for all tools.
        with open(tickets_path, 'r', encoding='utf-8') as f:
            self.tickets = json.load(f)
        
        self.embeddings = OpenAIEmbeddings(
            model=os.getenv('OPENAI_EMBEDDING_MODEL', 'openai/text-embedding-3-small'),
            api_key=os.getenv('OPENAI_API_KEY'),
            base_url="https://openrouter.ai/api/v1",
            check_embedding_ctx_length=False,
        )
        self._setup_vectorstore()
    
    def _setup_vectorstore(self):
        """Index all tickets into a semantic vector store for similarity retrieval."""
        documents = []
        for ticket in self.tickets:
            content = f"""Ticket ID: {ticket['ticket_id']}
Title: {ticket['title']}
Description: {ticket['description']}
Resolution: {ticket['resolution']}
Category: {ticket['category']}
Priority: {ticket['priority']}"""
            
            doc = Document(
                page_content=content,
                metadata={
                    'ticket_id': ticket['ticket_id'],
                    'category': ticket['category'],
                    'priority': ticket['priority']
                }
            )
            documents.append(doc)
        
        # Dedicated collection name avoids collisions with other module demos.
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name="solutions_agent"
        )
    
    def search_similar_tickets(self, query: str) -> str:
        """Search for similar tickets using semantic similarity."""
        if not query or not query.strip():
            return "Error: Please provide a search query."

        # Small-patch Exercise 4 behavior:
        # If the query explicitly asks for critical issues, apply a priority filter
        # using the existing search tool instead of adding a brand-new tool.
        if "critical" in query.lower():
            results = self.vectorstore.similarity_search(
                query,
                k=3,
                filter={"priority": "Critical"}
            )
        else:
            # Semantic retrieval is best for "how to fix" and fuzzy symptom queries.
            results = self.vectorstore.similarity_search(query, k=3)
        
        if not results:
            return "No similar tickets found."
        
        output = "Found similar tickets:\n\n"
        for i, doc in enumerate(results, 1):
            output += f"--- Ticket {i} ---\n{doc.page_content}\n\n"
        
        return output
    
    def get_ticket_by_id(self, ticket_id: str) -> str:
        """Retrieve a specific ticket by ID with error handling."""
        # Error handling
        if not ticket_id or not ticket_id.strip():
            return "Error: Please provide a ticket ID (e.g., TICK-001)"
        
        ticket_id = ticket_id.upper().strip()
        
        # Validate expected identifier shape before scanning dataset.
        if not ticket_id.startswith("TICK-"):
            return f"Error: Invalid format. Ticket IDs look like TICK-001, TICK-002, etc. You provided: '{ticket_id}'"
        
        for ticket in self.tickets:
            if ticket['ticket_id'] == ticket_id:
                return f"""Ticket ID: {ticket['ticket_id']}
Title: {ticket['title']}
Description: {ticket['description']}
Resolution: {ticket['resolution']}
Category: {ticket['category']}
Priority: {ticket['priority']}
Created: {ticket['created_date']}
Resolved: {ticket['resolved_date']}"""
        
        return f"Ticket '{ticket_id}' not found. Check the ID and try again."
    
    def search_by_category(self, category: str) -> str:
        """Find all tickets in a specific category."""
        if not category or not category.strip():
            available = list(set(t['category'] for t in self.tickets))
            return f"Error: Please provide a category. Available: {', '.join(available)}"
        
        category = category.strip()
        # Simple exact category matching (case-insensitive).
        matching = [t for t in self.tickets if t['category'].lower() == category.lower()]
        
        if not matching:
            available = list(set(t['category'] for t in self.tickets))
            return f"No tickets in category '{category}'. Available categories: {', '.join(available)}"
        
        output = f"Found {len(matching)} tickets in '{category}':\n\n"
        for ticket in matching:
            output += f"• [{ticket['ticket_id']}] {ticket['title']} (Priority: {ticket['priority']})\n"
        
        return output
    
    # Optional reference implementation (not required by small-edit exercise style)
    def search_by_priority(self, priority: str) -> str:
        """Find all tickets with a specific priority level."""
        if not priority or not priority.strip():
            available = list(set(t['priority'] for t in self.tickets))
            return f"Error: Please provide a priority. Available: {', '.join(available)}"
        
        priority = priority.strip()
        # Priority filtering supports urgency-focused triage style queries.
        matching = [t for t in self.tickets if t['priority'].lower() == priority.lower()]
        
        if not matching:
            available = list(set(t['priority'] for t in self.tickets))
            return f"No tickets with priority '{priority}'. Available: {', '.join(available)}"
        
        output = f"Found {len(matching)} tickets with {priority} priority:\n\n"
        for ticket in matching:
            output += f"• [{ticket['ticket_id']}] {ticket['title']} ({ticket['category']})\n"
        
        return output
    
    def get_ticket_statistics(self, input: str = "") -> str:
        """Get statistics about the ticket database."""
        total = len(self.tickets)
        
        # Aggregate counts manually for transparency in workshop code.
        categories = {}
        priorities = {}
        for ticket in self.tickets:
            categories[ticket['category']] = categories.get(ticket['category'], 0) + 1
            priorities[ticket['priority']] = priorities.get(ticket['priority'], 0) + 1
        
        output = f"Ticket Database Statistics:\n"
        output += f"Total Tickets: {total}\n\n"
        
        output += "By Category:\n"
        for cat, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
            output += f"  • {cat}: {count}\n"
        
        output += "\nBy Priority:\n"
        for pri, count in sorted(priorities.items(), key=lambda x: x[1], reverse=True):
            output += f"  • {pri}: {count}\n"
        
        return output
    
    def get_tools(self):
        """Get all tools with improved descriptions."""
        return [
            Tool(
                name="SearchSimilarTickets",
                func=self.search_similar_tickets,
                description="""Search for similar support tickets using semantic similarity.
Use this for troubleshooting questions like "how to fix X", "why is X happening", 
"users experiencing X", or finding similar past issues.
Input: A clear description of the problem or question.
This is the PRIMARY tool for "how to fix" questions."""
            ),
            Tool(
                name="GetTicketByID",
                func=self.get_ticket_by_id,
                description="""Retrieve details of a specific ticket by its exact ID.
Use when user mentions a specific ticket number like TICK-001, TICK-005, etc.
Input: A ticket ID (e.g., 'TICK-001').
Do NOT use this for searching - only for getting known ticket details."""
            ),
            Tool(
                name="SearchByCategory",
                func=self.search_by_category,
                description="""Find ALL tickets in a specific category.
Use when user asks "what X issues have we seen" or "show me all X tickets".
Categories include: Authentication, Database, Payment, Performance, Email, Mobile.
Input: Category name (e.g., 'Database', 'Authentication')."""
            ),
            Tool(
                name="GetTicketStatistics",
                func=self.get_ticket_statistics,
                description="""Get statistics and overview of the ticket database.
Use when user asks "how many tickets", "give me an overview", or "statistics".
No input needed - provides total count, category breakdown, and priority breakdown."""
            )
        ]
