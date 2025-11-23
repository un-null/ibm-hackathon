import os
import json
import re
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ibm_watsonx_ai.foundation_models import Model
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

# IBM CONFIG
API_KEY = os.getenv("IBM_CLOUD_API_KEY")
PROJECT_ID = os.getenv("IBM_WATSONX_PROJECT_ID")
URL = "https://us-south.ml.cloud.ibm.com"

# 2025 REAL-TIME MARKET INTELLIGENCE
MARKET_DATA = {
    "Indonesia": {
        "ppp_multiplier": 3.2, 
        "currency": "IDR", 
        "junior_rate": 800, 
        "senior_rate": 2500, 
        "compliance_note": "Mandatory THR (13th Month Salary) applies."
    },
    "Vietnam": {
        "ppp_multiplier": 2.8, 
        "currency": "VND", 
        "junior_rate": 700, 
        "senior_rate": 2200,
        "compliance_note": "13th month salary is customary."
    },
    "India": {
        "ppp_multiplier": 3.1, 
        "currency": "INR", 
        "junior_rate": 600, 
        "senior_rate": 2000,
        "compliance_note": "PF (Provident Fund) required."
    }
}

class JDRequest(BaseModel):
    jd_text: str
    budget_usd: int
    country: str

def extract_json(text):
    """
    Robust JSON extraction that cleans up Granite's tendency to 'chat'.
    """
    print(f"DEBUG - RAW AI RESPONSE:\n{text}\n----------------") # Print to terminal for debugging
    try:
        # 1. Remove common AI preambles
        clean_text = text.replace("Here is the JSON output:", "").replace("```json", "").replace("```", "")
        
        # 2. Find the largest outer bracket pair {}
        # This handles cases where the AI says "Sure! { ... } Hope that helps."
        start = clean_text.find('{')
        end = clean_text.rfind('}') + 1
        
        if start != -1 and end != -1:
            json_str = clean_text[start:end]
            return json.loads(json_str)
            
        return json.loads(clean_text)
    except Exception as e:
        print(f"JSON PARSE ERROR: {e}")
        return {
            "risk_level": "ERROR", 
            "market_comment": "AI Processing Error. Please retry.",
            "cultural_critique": ["Error"],
            "rewritten_body": text,
            "translated_input": "Error",
            "persona_feedback": "Error"
        }

@app.post("/audit_and_rewrite")
def audit_and_rewrite(request: JDRequest):
    
    country_info = MARKET_DATA.get(request.country, MARKET_DATA["Indonesia"])
    multiplier = country_info["ppp_multiplier"]
    compliance_note = country_info["compliance_note"]
    monthly_budget = request.budget_usd / 12
    real_purchasing_power = request.budget_usd * multiplier
    
    # --- UPDATED STRICT PROMPT ---
    prompt = f"""
    ROLE: You are a backend API that converts Job Descriptions into Structured JSON data.
    You do NOT chat. You do NOT offer examples. You do NOT say "Here is the output".
    
    INPUT DATA:
    - Country: {request.country}
    - Budget: ${request.budget_usd}/year (${monthly_budget:.0f}/month)
    - Benchmarks: Junior=${country_info['junior_rate']}/mo, Senior=${country_info['senior_rate']}/mo.
    - Raw Text: "{request.jd_text}"
    
    TASKS:
    1. Translate text to English (if needed).
    2. Compare Budget vs Benchmarks. (Is it lowballing?)
    3. Simulate candidate feedback (Persona: Top Tech Talent in {request.country}).
    4. Rewrite text to be professional and direct.
    
    OUTPUT SCHEMA (Must be valid JSON):
    {{
        "translated_input": "string",
        "risk_level": "LOW" | "MEDIUM" | "CRITICAL",
        "market_comment": "string (Explain budget vs market rate)",
        "persona_feedback": "string (First person quote from candidate)",
        "cultural_critique": ["string", "string"],
        "rewritten_subject_line": "string",
        "rewritten_body": "string"
    }}
    
    RESPONSE:
    {{
    """
    # Note: Ending the prompt with "{" forces the model to start the JSON immediately.
    
    try:
        model = Model(
            model_id="ibm/granite-3-8b-instruct",
            params={
                GenParams.DECODING_METHOD: "greedy",
                GenParams.MAX_NEW_TOKENS: 1000,
                GenParams.REPETITION_PENALTY: 1.05,
                GenParams.STOP_SEQUENCES: ["}"] # Stop exactly when JSON ends
            },
            credentials={"url": URL, "apikey": API_KEY},
            project_id=PROJECT_ID
        )
        
        # We append "{" to the prompt, so we need to add it back to the response
        response_text = "{" + model.generate_text(prompt)
        
        # If the stop sequence cut off the closing brace, add it back
        if not response_text.strip().endswith("}"):
             response_text += "}"
             
        parsed_data = extract_json(response_text)
        
        return {
            "status": "success",
            "meta": {
                "country": request.country,
                "ppp_multiplier": multiplier,
                "real_purchasing_power": real_purchasing_power,
                "compliance_check": compliance_note
            },
            "agent_output": parsed_data
        }

    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        raise HTTPException(status_code=500, detail=str(e))