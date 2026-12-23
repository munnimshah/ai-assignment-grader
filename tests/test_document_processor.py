import os
import unittest
from docx import Document
from modules.document_processor import DocumentProcessor


class TestDocumentProcessor(unittest.TestCase):
    def setUp(self):
        self.processor = DocumentProcessor()
        self.questions = [
            {"question": "Explain Artificial Intelligence.", "marks": 5},
            {"question": "Explain Machine Learning.", "marks": 5},
        ]
        self.student_text = """
Question 1: Explain Artificial Intelligence.
Artificial Intelligence enables machines to perform tasks that normally require human intelligence.

Question 2: Explain Machine Learning.
Machine Learning allows computers to learn from data and improve their performance.
"""

    def test_extract_answers(self):
        answers = self.processor.extract_answers(self.student_text, self.questions)
        self.assertEqual(len(answers), 2)
        self.assertIn("Artificial Intelligence enables machines", answers[0])
        self.assertIn("Machine Learning allows computers", answers[1])

    def test_missing_answer(self):
        text = """
Question 1: Explain Artificial Intelligence.
Artificial Intelligence enables machines to perform tasks.
"""
        answers = self.processor.extract_answers(text, self.questions)
        self.assertEqual(len(answers), 2)
        self.assertEqual(answers[1], "")

    def test_cover_page_multiline_student_details(self):
        cover_text = """
BAHRIA UNIVERSITY ISLAMABAD
H-11 Campus | Department of Computer Science
Civics & Community Engagement
ASSIGNMENT 03
Responsible Citizenship
Submitted by
Sam Jordan Lee
Enrollment No.
00-000000-002
Class / Section
BSAI-3A
Submitted to
Ms. Jane Smith
"""
        details = self.processor.extract_student_details(cover_text)
        self.assertEqual(details["student_name"], "Sam Jordan Lee")
        self.assertEqual(details["registration_number"], "00-000000-002")

    def test_inline_typo_enrollment_and_trailing_dots(self):
        text_a = "Name : Avery Hall\nEnrollement : 00-000000-012\nSubmitted To : Ma'am Jane Smith"
        det_a = self.processor.extract_student_details(text_a)
        self.assertEqual(det_a["student_name"], "Avery Hall")
        self.assertEqual(det_a["registration_number"], "00-000000-012")

        text_b = "Name: Robin Taylor West.\nEnrollment:00-000000-038.\nTeacher: Ms. Jane Smith."
        det_b = self.processor.extract_student_details(text_b)
        self.assertEqual(det_b["student_name"], "Robin Taylor West")
        self.assertEqual(det_b["registration_number"], "00-000000-038")

    def test_zero_padded_and_unlabelled_single_question_extraction(self):
        q = [{"question": "Write a detailed note on Responsible Citizenship. ", "marks": 10}]
        text_padded = "Name: Avery Hall\nQUESTION \u2013 01\nWrite a detailed note on Responsible Citizenship.\nANSWER\nResponsible citizenship involves duties and rights."
        ans_padded = self.processor.extract_answers(text_padded, q)
        self.assertIn("Responsible citizenship involves duties and rights.", ans_padded[0])
        self.assertFalse(ans_padded[0].upper().startswith("ANSWER"))

        text_unlabelled = "Name: Ali Khan\nEnrollment: 00-000000-099\nResponsible citizenship requires respecting laws and democratic participation."
        ans_unlabelled = self.processor.extract_answers(text_unlabelled, q)
        self.assertIn("respecting laws and democratic participation", ans_unlabelled[0])

    def test_extract_docx(self):
        file_path = "tests/test_sample.docx"
        document = Document()
        document.add_paragraph("Artificial Intelligence is an important field.")
        document.save(file_path)
        try:
            text = self.processor.extract_docx(file_path)
            self.assertIn("Artificial Intelligence", text)
        finally:
            if os.path.exists(file_path):
                os.remove(file_path)


if __name__ == "__main__":
    unittest.main()
