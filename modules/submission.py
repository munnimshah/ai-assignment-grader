
class StudentSubmission:
    def __init__(self, student_name, registration_number, assignment_title):
        self.student_name = student_name
        self.registration_number = registration_number
        self.assignment_title = assignment_title
        self.answers = []
    def add_answer(self, question, answer):
        self.answers.append({
            "question": question,
            "answer": answer
        })
    def get_submission(self):
        return {
            "student_name": self.student_name,
            "registration_number": self.registration_number,
            "assignment_title": self.assignment_title,
            "answers": self.answers
        }
