from pypdf import PdfReader
import sys

def extract_pdf_content(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    # Extract first 5 pages and the last page (usually conclusion/references)
    pages_to_read = list(range(min(5, len(reader.pages)))) + [len(reader.pages)-1]
    for i in pages_to_read:
        page = reader.pages[i]
        text += f"\n--- PAGE {i+1} ---\n"
        text += page.extract_text()
    return text

if __name__ == "__main__":
    content = extract_pdf_content(r"D:\NLP Project\Signal_from_Human_Noise.pdf")
    print(content)
