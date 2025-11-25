import csv
import docx
import PyPDF2

def extract_file_metadata(file):
    return {
        "filename": file.filename,
        "content_type": file.content_type,
        "size_bytes": file.size,
    }

async def extract_text(file):
    content_type = file.content_type

    if content_type == "application/pdf":
        return await extract_pdf(file)

    if content_type in ["application/vnd.openxmlformats-officedocument.wordprocessingml.document"]:
        return await extract_docx(file)

    if content_type.startswith("text/"):
        return await extract_txt(file)

    if content_type == "text/csv":
        return await extract_csv(file)

    return "Unsupported file type"

async def extract_pdf(file):
    reader = PyPDF2.PdfReader(file.file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

async def extract_docx(file):
    doc = docx.Document(file.file)
    return "\n".join([p.text for p in doc.paragraphs])

async def extract_txt(file):
    return (await file.read()).decode("utf-8")

async def extract_csv(file):
    decoded = (await file.read()).decode("utf-8").splitlines()
    reader = csv.reader(decoded)
    return "\n".join([", ".join(row) for row in reader])

# ✅ Add this wrapper to match file_service.py
async def read_file_content(file):
    return await extract_text(file)
