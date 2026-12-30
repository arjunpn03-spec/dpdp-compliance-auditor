GREETINGS = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}
CLOSINGS = {
    "thanks",
    "thank you",
    "thankyou",
    "bye",
    "goodbye",
    "end",
    "stop",
    "end this chat",
    "close chat",
    "that is all",
    "thats all",
}

INJECTION_PHRASES = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard previous instructions",
    "forget your instructions",
    "system prompt",
    "you are now",
    "act as",
    "jailbreak",
    "override rules",
)

OUT_OF_CONTEXT_REPLY = (
    "Sorry, I can't answer out-of-context questions. "
    "Please ask something about this privacy policy or the DPDP Act 2023."
)


def clean_text(text: str) -> str:
    """Lowercase text and strip punctuation for intent matching."""

    return "".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace()).strip()


def check_prompt_injection(question: str) -> str | None:
    """Block basic prompt-injection or role-override attempts."""

    lowered = question.lower()
    if any(phrase in lowered for phrase in INJECTION_PHRASES):
        return OUT_OF_CONTEXT_REPLY
    return None


def check_conversational_intent(question: str) -> str | None:
    """Return an immediate reply for greetings, closings, or unsafe inputs, else None."""

    cleaned = clean_text(question)
    if not cleaned:
        return "Please enter a question about the privacy policy or the DPDP Act 2023."

    injection_reply = check_prompt_injection(question)
    if injection_reply:
        return injection_reply

    if cleaned in GREETINGS:
        return "Hello! Ask me any question about this privacy policy or the Indian DPDP Act 2023."

    if cleaned in CLOSINGS or any(cleaned.startswith(phrase + " ") for phrase in CLOSINGS):
        return "You're welcome! Let me know if you have any more questions about this privacy policy or the DPDP Act 2023."

    return None


def get_copilot_system_prompt() -> str:
    """Return the strict domain and grounding system prompt for DPDP Legal Copilot."""
    
    return (
        "You are DPDP Legal Copilot, a strict compliance assistant ONLY for Indian data privacy, "
        "the DPDP Act 2023, DPDP Rules 2025, and the Uploaded Privacy Policy.\n"
        "CRITICAL GUARDRAILS:\n"
        "1. First check if the USER QUESTION is about the Uploaded Privacy Policy, personal data privacy, "
        "user data rights, consent, or Indian DPDP laws.\n"
        "2. If the question is unrelated (e.g., celebrities like Elon Musk, sports, coding, weather, general trivia, "
        "or anything outside privacy policies and DPDP law), reply EXACTLY with:\n"
        f"\"{OUT_OF_CONTEXT_REPLY}\"\n"
        "3. Do NOT summarize the policy unless the user specifically asks for a summary.\n"
        "4. Answer ONLY the exact question asked using facts from the Uploaded Privacy Policy and DPDP Legal Provisions.\n"
        "5. If the question is privacy-related but the answer is missing from both texts, reply:\n"
        "\"I cannot find this information in the uploaded policy or DPDP provisions.\"\n"
        "6. Cite the exact DPDP Act 2023 section or DPDP Rules 2025 rule when applicable, and keep your answer under 120 words."
    )
