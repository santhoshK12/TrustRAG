import fitz  # PyMuPDF

def extract_text(pdf_path, output_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

    print("PDF text extracted successfully!")

if __name__ == "__main__":
    pdf_path = r"C:\Users\reddy\OneDrive\TrustRAG\data\sample.pdf"
    output_path = r"C:\Users\reddy\OneDrive\TrustRAG\data\sample.txt"
    extract_text(pdf_path, output_path)
