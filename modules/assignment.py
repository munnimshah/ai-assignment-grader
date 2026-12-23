
class Assignment:
    def __init__(self, title, subject, total_marks):
        self.title = title
        self.subject = subject
        self.total_marks = total_marks
        self.questions = []
    def add_question(self, question, marks):
        self.questions.append({"question": question, "marks": marks})
    def get_details(self):
        return {
            "title": self.title,
            "subject": self.subject,
            "total_marks": self.total_marks,
            "questions": self.questions
        }
