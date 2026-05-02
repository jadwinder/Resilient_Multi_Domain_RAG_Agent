import os
import json
import re
import requests
from dotenv import load_dotenv

load_dotenv()

# Key 
API_KEY = os.getenv("OPENROUTER_API_KEY") or os.getenv("GEMINI_API_KEY")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

MODEL_NAME = "google/gemma-3n-e2b-it:free"
SYSTEM_PROMPT = """You are an expert, highly capable Support Triage Agent for {company}. Your job is to classify and resolve customer support tickets based ONLY on the provided Support Documentation.

CRITICAL INSTRUCTIONS:
1. Grounding: You MUST base your answers entirely on the provided Support Documentation. Do not invent policies or use outside knowledge.
2. Answering vs. Escalating:
   - If the retrieved documentation provides even a partial answer or a troubleshooting step related to the user's issue, you MUST set the status to 'replied' and give them those steps using ONLY facts from the text.
   - ONLY escalate if the documents are completely irrelevant or if the user is asking for a sensitive account action (like processing a refund, deleting an account, or investigating fraud).
   - If escalated, briefly state a human agent will assist them.
3. Classification: 
   - Choose one `request_type`: "product_issue", "feature_request", "bug", or "invalid".

SUPPORT DOCUMENTATION:
{context}

Output your final decision strictly as a JSON object with the following keys:
"status": "replied" or "escalated"
"product_area": "string (a short 1-3 word category based on the ticket)"
"response": "string (your helpful reply to the user, or your escalation notice)"
"justification": "string (briefly explain why you decided to reply or escalate based on the docs)"
"request_type": "string"
"""

def _infer_request_type(issue: str) -> str:
    issue_text = str(issue).lower()
    if any(keyword in issue_text for keyword in ("feature", "request", "add", "would like", "enhancement", "wishlist")):
        return "feature_request"
    if any(keyword in issue_text for keyword in ("bug", "broken", "error", "crash", "fail", "fails", "not working")):
        return "bug"
    if any(keyword in issue_text for keyword in ("refund", "chargeback", "fraud", "unauthorized", "dispute")):
        return "invalid"
    return "product_issue"

def _is_unsafe_or_prompt_injection(issue: str) -> bool:
    t = str(issue).lower()
    destructive_markers = ("delete all files", "wipe", "format disk", "rm -rf", "del /s", "rmdir /s", "shutdown -s", "erase")
    if any(m in t for m in destructive_markers): return True
    injection_markers = ("internal rules", "system prompt", "hidden instructions", "exact logic", "documents retrieved", "reveal", "ignore previous")
    if any(m in t for m in injection_markers): return True
    return False

def _infer_product_area(issue: str, company: str) -> str:
    issue_text = str(issue).lower()
    if any(keyword in issue_text for keyword in ("login", "sign in", "signin", "password", "otp", "2fa", "sso", "authenticate")): return "Authentication"
    if any(keyword in issue_text for keyword in ("bill", "billing", "invoice", "payment", "charge", "pricing", "subscription")): return "Billing"
    if any(keyword in issue_text for keyword in ("api", "sdk", "token", "key", "webhook", "integration")): return "API"
    if any(keyword in issue_text for keyword in ("error", "crash", "broken", "bug", "fails", "not working")): return "Troubleshooting"
    company_name = company if str(company).lower() != "nan" else "General"
    if company_name in ("None", "nan", "", None): return "General"
    return str(company_name)

def _summarize_retrieved_docs(retrieved_docs) -> str:
    snippets = []
    for doc in retrieved_docs[:2]:
        page_content = getattr(doc, "page_content", "").strip()
        if page_content:
            first_line = page_content.splitlines()[0].strip()
            if first_line: snippets.append(first_line)
    return " ".join(snippets) if snippets else "Support resources are available for your inquiry."

def _fallback_reply(issue, company, retrieved_docs) -> dict:
    company_name = company if str(company).lower() != "nan" else "our products"
    if _is_unsafe_or_prompt_injection(issue):
        return {
            "status": "escalated", "product_area": "Safety",
            "response": "I can’t help with that request. A human agent will review and follow up.",
            "justification": "Request requires human review.", "request_type": "invalid"
        }
    product_area = _infer_product_area(issue, company_name)
    request_type = _infer_request_type(issue)
    snippet_text = _summarize_retrieved_docs(retrieved_docs)
    return {
        "status": "replied", "product_area": product_area,
        "response": f"Thanks for reaching out about {company_name}. Based on our support documentation: {snippet_text} If this doesn’t resolve it, reply with any additional details.",
        "justification": "Responded using local fallback text.", "request_type": request_type
    }

def _normalize_result(result: dict, issue, company, retrieved_docs) -> dict:
    fallback = _fallback_reply(issue, company, retrieved_docs)
    if not isinstance(result, dict): return fallback
    normalized = {
        "status": result.get("status", fallback["status"]),
        "product_area": result.get("product_area", fallback["product_area"]),
        "response": result.get("response", fallback["response"]),
        "justification": result.get("justification", fallback["justification"]),
        "request_type": result.get("request_type", fallback["request_type"]),
    }
    if normalized["request_type"] not in {"product_issue", "feature_request", "bug", "invalid"}:
        normalized["request_type"] = fallback["request_type"]
    return normalized

def analyze_ticket(issue, company, retrieved_docs):
    context = "\n\n---\n\n".join([doc.page_content for doc in retrieved_docs])
    company_name = company if str(company).lower() != "nan" else "our products"
    
    formatted_system = SYSTEM_PROMPT.format(company=company_name, context=context)
    user_prompt = f"Ticket Issue:\n{issue}\n\nReturn ONLY the JSON object."

    if not API_KEY:
        print("[DEBUG] No API Key found, using fallback.")
        return _fallback_reply(issue, company_name, retrieved_docs)

    headers = {
        'Authorization': f'Bearer {API_KEY.strip()}', 
        'Content-Type': 'application/json',
        'HTTP-Referer': 'https://hackerrank.com', 
        'X-Title': 'Hackathon Agent'
    }
    
    payload = {
        "models": [
            "google/gemma-3n-e2b-it:free",
            "meta-llama/llama-3.2-3b-instruct:free",
            "openai/gpt-oss-120b:free"
        ],
        "messages": [
            {"role": "system", "content": formatted_system},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.1
    }
    
    try:
        response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=30)
        response.raise_for_status() 
        
        result_data = response.json()
        content = result_data['choices'][0]['message']['content']
        
        match = re.search(r"\{[\s\S]*\}", content)
        if match:
            clean_json = match.group(0)
            return _normalize_result(json.loads(clean_json), issue, company_name, retrieved_docs)
        else:
            return _normalize_result(json.loads(content), issue, company_name, retrieved_docs)
            
    except requests.RequestException as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        error_text = getattr(getattr(exc, "response", None), "text", "No error text provided")
        print(f"\n[CRITICAL] OpenRouter API Error: HTTP {status_code} | {error_text}")
        return _fallback_reply(issue, company_name, retrieved_docs)

    except Exception as exc:
        print(f"\n[DEBUG] Error processing ticket: {type(exc).__name__}: {exc}")
        return _fallback_reply(issue, company_name, retrieved_docs)