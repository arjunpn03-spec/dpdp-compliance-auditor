import os
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from app.pdf_utils import extract_policy_text, generate_remediation_pdf
from app.rag_engine import answer_question, audit_policy

app = FastAPI(title="DPDP Compliance Auditor API")

STATIC_INDEX = os.path.join("app", "static", "index.html")

# --- Request Schemas ---
class PdfRequest(BaseModel):
    audit_result: dict

class ChatRequest(BaseModel):
    policy_text: str
    question: str

# --- Routes ---
@app.get("/")
def serve_frontend():
    """Serve the single-page frontend."""

    return FileResponse(STATIC_INDEX)

@app.post("/api/audit")
async def run_audit(
    file: UploadFile | None = File(default=None),
    raw_text: str | None = Form(default=None),
    ):
    """Extract policy text from PDF or raw text and run DPDP compliance audit."""
    
    policy_text = ""

    try:
        if file and file.filename:
            if not file.filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
            file_bytes = await file.read()
            policy_text = extract_policy_text(file_bytes)
        elif raw_text and raw_text.strip():
            policy_text = raw_text.strip()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}")

    if len(policy_text) < 50:
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid PDF or paste at least 50 characters of privacy policy text.",
        )

    try:
        audit_result = audit_policy(policy_text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audit engine error: {exc}")

    return {
        "extracted_text": policy_text,
        "audit_result": audit_result,
    }


@app.post("/api/download-pdf")
def download_remediation_pdf(payload: PdfRequest):
    """Generate and return the downloadable Remediation PDF report."""

    pdf_bytes = generate_remediation_pdf(payload.audit_result)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=DPDP_Remediation_Report.pdf"},
    )

@app.post("/api/chat")
def chat_with_policy(payload: ChatRequest):
    """Answer follow-up legal questions grounded in the uploaded policy and DPDP laws."""

    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer = answer_question(payload.policy_text, payload.question)
    return {"answer": answer}