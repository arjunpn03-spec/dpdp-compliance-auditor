import os
import chromadb
import ollama
from pydantic import BaseModel

CHROMA_DIR = os.path.join("data", "chroma_db")
COLLECTION_NAME = "dpdp_statutes"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"


# --- Pydantic Schemas ---
class CompliantClause(BaseModel):
    requirement: str
    dpdp_citation: str


class NonCompliantClause(BaseModel):
    clause_quote: str
    issue: str
    dpdp_citation: str
    suggested_rewrite: str


class AuditReport(BaseModel):
    compliance_score: int
    risk_level: str
    summary: str
    compliant_clauses: list[CompliantClause]
    non_compliant_clauses: list[NonCompliantClause]
    action_checklist: list[str]


# --- Vector Search & LLM Functions ---
def get_collection():
    """Connect to the local ChromaDB vector store."""

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def retrieve_laws(query_text: str, top_k: int = 5) -> str:
    """Embed query text with Ollama and fetch relevant DPDP sections."""

    collection = get_collection()
    query_vec = ollama.embed(model=EMBED_MODEL, input=[query_text[:2000]])["embeddings"][0]
    results = collection.query(query_embeddings=[query_vec], n_results=top_k)

    blocks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        blocks.append(f"[{meta['source']} - Page {meta['page']}]: {doc}")
    return "\n\n".join(blocks)


def audit_policy(policy_text: str) -> dict:
    """Audit a privacy policy against DPDP statutes and return structured JSON."""

    relevant_laws = retrieve_laws(policy_text, top_k=6)

    prompt = f"""You are an Indian DPDP Act 2023 & DPDP Rules 2025 compliance auditor.
    Compare the Company Privacy Policy below against the Retrieved DPDP Legal Provisions.

    Rules:
    - compliance_score: integer from 0 to 100.
    - risk_level: "High Risk", "Moderate Risk", or "Low Risk".
    - summary: 2-sentence executive summary of overall DPDP compliance.
    - Cite exact DPDP Act 2023 sections (e.g., Section 5 Notice, Section 6 Consent, Section 8 Safeguards, Sections 11-14 Rights) or DPDP Rules 2025.
    - For every non-compliant or missing requirement, quote the relevant policy text (or state "Missing Clause"), explain the issue, cite the law, and provide a compliant replacement clause.
    - action_checklist: 3 to 5 clear, prioritized steps the company should take next.

    --- RETRIEVED DPDP LEGAL PROVISIONS ---
    {relevant_laws}

    --- COMPANY PRIVACY POLICY ---
    {policy_text[:6000]}
    """

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=AuditReport.model_json_schema(),
        options={"temperature": 0.1},
    )
    report = AuditReport.model_validate_json(response["message"]["content"])
    return report.model_dump()


def answer_question(policy_text: str, question: str) -> str:
    """Answer a follow-up legal question strictly grounded in the policy and DPDP laws."""

    relevant_laws = retrieve_laws(question, top_k=4)

    system_rules = (
        "You are a strict DPDP Act 2023 & DPDP Rules 2025 compliance assistant. "
        "Follow these rules:\n"
        "1. Answer ONLY using facts from the Uploaded Privacy Policy and DPDP Legal Provisions provided.\n"
        "2. Do NOT use outside knowledge or guess. If the answer is not in the context, reply: "
        "'I cannot find this information in the uploaded policy or DPDP provisions.'\n"
        "3. Always cite the exact DPDP Act 2023 section or DPDP Rules 2025 rule.\n"
        "4. Keep your answer concise, structured in short bullet points, and under 150 words."
    )

    user_context = f"""--- DPDP LEGAL PROVISIONS ---
    {relevant_laws}

    --- UPLOADED PRIVACY POLICY ---
    {policy_text[:4000]}

    --- USER QUESTION ---
    {question}
    """

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_rules},
            {"role": "user", "content": user_context},
        ],
        options={"temperature": 0.0},
    )
    return response["message"]["content"].strip()
