
class Rubric:
    def __init__(self):
        self.criteria = []
    def add_criteria(self, question, description, marks):
        self.criteria.append({
            "question": question,
            "description": description,
            "marks": marks
        })
    def get_rubric(self):
        return self.criteria
    def get_total_marks(self):
        return sum(item["marks"] for item in self.criteria)
