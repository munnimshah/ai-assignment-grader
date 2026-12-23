class ResultManager:
    """Collects per-question grading outcomes for a single student submission."""

    def __init__(self):
        self.results = []

    def add_result(
        self,
        student_name,
        registration_number,
        question,
        result,
        feedback,
        max_marks=0,
        submission_id="",
        file_name="",
        assignment_title="",
    ):
        self.results.append({
            "student_name": student_name,
            "registration_number": registration_number,
            "question": question,
            "similarity": result["similarity"],
            "nlp_marks": result["similarity_marks"],
            "ml_marks": result["ml_marks"],
            "final_marks": result["final_marks"],
            "performance": feedback["performance"],
            "feedback": feedback["suggestion"],
            "max_marks": max_marks,
            "submission_id": submission_id,
            "file_name": file_name,
            "assignment_title": assignment_title,
        })

    def get_results(self):
        return self.results

    def calculate_total(self, registration_number):
        total = 0.0
        for result in self.results:
            if result["registration_number"] == registration_number:
                total += float(result["final_marks"])
        return round(total, 2)
