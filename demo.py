"""Run a local demonstration on fictional submissions, without a web server."""
import csv
from pathlib import Path
from docx import Document
from reportlab.pdfgen.canvas import Canvas
from modules.document_processor import DocumentProcessor
from modules.ai_grader import AIGrader
from modules.feedback_generator import FeedbackGenerator
from modules.report_generator import ReportGenerator

QUESTION = "Explain how a queue works."
REFERENCE = "A queue inserts items at the rear and removes items from the front in first in first out order."
SAMPLES = [
    ("Demo One", "01.pdf", REFERENCE),
    ("Demo Two", "02.docx", "A queue removes items from the front."),
    ("Demo Three", "03.pdf", "Orchids grow in tropical forests."),
]
OUT = Path("demo_output")


def make_input(name, filename, answer):
    path = OUT / filename
    lines = [f"Name: {name}", "Enrollment: 00-000000-0" + filename[:2],
             "Question 1: " + QUESTION, "Answer", answer]
    if path.suffix == ".pdf":
        pdf = Canvas(str(path), pagesize=(720, 360))
        pdf.setFont("Helvetica", 13)
        for i, line in enumerate(lines):
            pdf.drawString(30, 315 - i * 35, line)
        pdf.save()
    else:
        doc = Document()
        for line in lines:
            doc.add_paragraph(line)
        doc.save(path)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    print("Question 1   " + QUESTION)
    print("Reference    " + REFERENCE)
    processor = DocumentProcessor()
    grader = AIGrader()
    rows = []
    for name, filename, answer in SAMPLES:
        path = make_input(name, filename, answer)
        read = processor.extract_docx if path.suffix == ".docx" else processor.extract_pdf
        text = read(str(path))
        details = processor.extract_student_details(text, file_name=filename)
        response = processor.extract_answers(text, [{"question": QUESTION, "marks": 10}])[0]
        if response.strip() != answer or details["student_name"] != name:
            raise ValueError(f"Verify extraction for {filename}")
        score = grader.grade_answer(response, REFERENCE, 10, question=QUESTION)
        feedback = FeedbackGenerator().generate_feedback(score, 10)
        print(f"\n{filename}    {name}    {response}")
        print(f"NLP {score['similarity_marks']:.2f}    ML {score['ml_marks']:.2f}    "
              f"Final {score['final_marks']:.2f} / 10    {feedback['performance']}")
        rows.append({**details, "file_name": filename, "total_obtained": score["final_marks"],
                     "total_possible": 10, "average_similarity": score["similarity"]})
    with (OUT / "marks.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    ReportGenerator().generate_report(rows, str(OUT / "grades.pdf"), 10, "Queues", "Data Structures")
    print("\nSaved demo_output/grades.pdf and demo_output/marks.csv")
    reverse = REFERENCE.replace("inserts", "does not insert")
    check = grader.grade_answer(reverse, REFERENCE, 10, question=QUESTION)
    print(f"Review case: {reverse}")
    print(f"Contradiction scored {check['final_marks']:.2f} / 10. Check the meaning manually.")


if __name__ == "__main__":
    main()
