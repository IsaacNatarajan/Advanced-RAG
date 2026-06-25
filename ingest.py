import os
import pdfplumber
import re

def clean_text(text):
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'^\d+$', '', text, flags=re.MULTILINE)
    text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\$\%\/]', '', text)
    text = text.strip()
    return text

def load_pdfs():
    documents = []
    pdf_dir = "data/pdfs"
    
    for filename in os.listdir(pdf_dir):
        if filename.endswith(".pdf"):
            filepath = os.path.join(pdf_dir, filename)
            print(f"Loading {filename}...")
            
            with pdfplumber.open(filepath) as pdf:
                full_text = ""
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        full_text += text + "\n"
            
            cleaned = clean_text(full_text)
            documents.append({
                "filename": filename,
                "text": cleaned,
                "num_chars": len(cleaned)
            })
            print(f"Cleaned text: {len(cleaned)} characters")
    
    return documents

if __name__ == "__main__":
    documents = load_pdfs()
    print(f"\nTotal documents loaded: {len(documents)}")

    for doc in documents:
        print(f"\nFilename: {doc['filename']}")
        print(f"Characters: {doc['num_chars']}")
        print(f"Preview:\n{doc['text'][:500]}")