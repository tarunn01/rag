"""
Generates sample PDF and DOCX files in ./docs for testing the RAG pipeline.
Run once: python create_samples.py
"""

import os
import fitz  # PyMuPDF
from docx import Document

DOCS_FOLDER = "./docs"
os.makedirs(DOCS_FOLDER, exist_ok=True)

# ---------------------------------------------------------------------------
# Sample 1: Company Policy PDF
# ---------------------------------------------------------------------------
pdf_text = """
ACME Corporation — Employee Handbook (2025 Edition)

Chapter 1: Leave Policy

All full-time employees are entitled to 24 days of paid leave per calendar year. Leave must be 
approved by the reporting manager at least 3 business days in advance. Unused leave cannot be 
carried forward beyond March 31 of the following year. Sick leave is separate and allows up to 
12 days per year with a medical certificate required for absences exceeding 2 consecutive days.

Chapter 2: Remote Work Policy

Employees may work remotely up to 3 days per week with manager approval. A stable internet 
connection and a dedicated workspace are mandatory. Remote employees must be available on 
company communication tools between 10:00 AM and 4:00 PM local time. Equipment provided 
by the company must be returned within 7 days of employment termination.

Chapter 3: Expense Reimbursement

Business travel expenses are reimbursed within 14 business days of submitting receipts through 
the expense portal. The daily meal allowance is $50 for domestic travel and $75 for international 
travel. Hotel bookings must not exceed $200 per night unless pre-approved by the finance team. 
Uber and taxi rides are reimbursed for airport transfers only. Personal vehicle mileage is 
reimbursed at $0.655 per mile.

Chapter 4: Code of Conduct

Employees must not share confidential company information with external parties. Use of company 
resources for personal projects is prohibited. Harassment of any form will result in immediate 
disciplinary action. All employees must complete annual compliance training by December 31 
each year. Violations may result in termination.

Chapter 5: Performance Reviews

Performance reviews are conducted bi-annually in June and December. Employees are rated on a 
scale of 1 to 5. A rating below 2 in two consecutive reviews triggers a Performance Improvement 
Plan (PIP) lasting 90 days. Promotions require a minimum rating of 4 in the most recent review 
and at least 18 months in the current role.
"""

doc = fitz.open()
page = doc.new_page()
page.insert_text((50, 50), pdf_text, fontsize=11)
doc.save(os.path.join(DOCS_FOLDER, "Three_shots.pdf"))
doc.close()
print("Created: docs/Threee_shots.pdf")

# ---------------------------------------------------------------------------
# Sample 2: Product FAQ DOCX
# ---------------------------------------------------------------------------
docx = Document()
docx.add_heading(" Three shorts novel", level=1)

qa_pairs = [
    (
        "Who edited Three Short Novels: Glenfell; Andrew of Padua, the Improvisatore; The Omen?",
        "The book was edited by Angela Esterhammer",
    ),
    (
        "Which publisher released Three Short Novels in 2020?",
        "The book was published by Edinburgh University Press in 2020.",
    ),
    (
        "What are the three novels included in the volume Three Short Novels?",
        " The three novels are Glenfell, Andrew of Padua, the Improvisatore, and The Omen.",
    ),
    (
        "Who was John Galt?",
        "John Galt was a popular and prolific Scottish writer of the nineteenth century who wrote in many genres and drew inspiration from his experiences in Scotland, England, Europe, and North America.",
    ),
    (
        "Why was the Edinburgh Edition of the Works of John Galt created?",
        "The Edinburgh Edition was created to present a fuller range of John Galt's fiction in authoritative texts, along with historical context, annotations, and explanatory materials.",
    ),
    (
        "What was the purpose of the Periodical Novelist series?",
        "The series aimed to publish short novels and tales at an affordable price for both private readers and circulating libraries.",
    ),
    (
        "What type of narrative structure is used in Andrew of Padua, the Improvisatore?",
        "It uses a story-within-a-story structure, where a narrator recounts the life story of an improvisational poet.",
    ),
]

for question, answer in qa_pairs:
    docx.add_heading(question, level=2)
    docx.add_paragraph(answer)

docx.save(os.path.join(DOCS_FOLDER, "product_faq.docx"))
print("Created: docs/product_faq.docx")

print("\nDone. Now run: python ingest.py")
