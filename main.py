import pandas as pd
import os
import time
import stat
from retriever import get_vector_db, search_knowledge_base
from agent import analyze_ticket

def main():
    print("Loading Vector Database...")
    db = get_vector_db()
    
    input_csv = "../support_tickets/support_tickets.csv"
    output_csv = "../support_tickets/output.csv"
    
    # Fallback to sample if the main file isn't there yet during testing
    if not os.path.exists(input_csv):
        print(f"Warning: {input_csv} not found. Trying sample file...")
        input_csv = "../support_tickets/sample_support_tickets.csv"
        
    print(f"Loading tickets from {input_csv}...")
    df = pd.read_csv(input_csv)

    df.columns = [c.strip().lower() for c in df.columns]

    issue_col = None
    company_col = None
    for c in df.columns:
        if c in ("issue", "description", "text", "body", "message", "subject"):
            issue_col = c
            break
    for c in df.columns:
        if c in ("company", "company_name", "vendor", "org"):
            company_col = c
            break

    if issue_col is None:
        raise KeyError("Could not find an issue column in the CSV. Expected one of: issue, description, text, body, message, subject")
    if company_col is None:
        company_col = None
    
    results = []
    
    for index, row in df.iterrows():
        issue = row[issue_col]
        company = row[company_col] if company_col and company_col in df.columns else row.get('company', None) if hasattr(row, 'get') else None
        # Normalize empty/NaN company entries
        if pd.isna(company) or company is None:
            company = 'None'
        
        print(f"\nProcessing Ticket {index + 1}/{len(df)} (Company: {company})...")
        
        # 1. Search the database for the 3 most relevant chunks
        retrieved_docs = search_knowledge_base(db, issue, company_filter=company, k=7)
        
        # 2. Pass the issue 
        analysis = analyze_ticket(issue, company, retrieved_docs)
        
        # 3. Save the results matching the required output schema
        results.append({
            "status": analysis.get('status', 'escalated'),
            "product_area": analysis.get('product_area', 'Unknown'),
            "response": analysis.get('response', ''),
            "justification": analysis.get('justification', ''),
            "request_type": analysis.get('request_type', 'invalid')
        })
        
        print(f" -> Status: {analysis.get('status')} | Type: {analysis.get('request_type')}")

    # Write everything to the output CSV
    output_df = pd.DataFrame(results)
    try:
        output_df.to_csv(output_csv, index=False)
        print(f"\nAll tickets processed! Results saved to {output_csv}")
    except PermissionError:
        try:
            if os.path.exists(output_csv):
                os.chmod(output_csv, stat.S_IWRITE)
                output_df.to_csv(output_csv, index=False)
                print(f"\nAll tickets processed! Results saved to {output_csv} (after clearing readonly)")
            else:
                raise
        except Exception:
            fallback = f"../support_tickets/output_{int(time.time())}.csv"
            output_df.to_csv(fallback, index=False)
            print(f"\nPermission denied writing {output_csv}. Saved to {fallback} instead.")
    except Exception as e:
        print(f"Failed to write output CSV: {e}")
        raise

if __name__ == "__main__":
    main()