class FeedbackGenerator:
    """Generates performance tiers and concept-aware feedback for graded student answers."""

    def generate_feedback(self, result, max_marks):
        final_marks = float(result.get("final_marks", 0.0))
        similarity = float(result.get("similarity", 0.0))
        matched = result.get("matched_concepts") or []
        missing = result.get("missing_concepts") or []

        percentage = (final_marks / float(max_marks)) * 100.0 if max_marks > 0 else 0.0

        if percentage >= 80:
            performance = "Excellent"
            base = "Answer aligns closely with the teacher's reference answer and covers the core concepts thoroughly."
        elif percentage >= 65:
            performance = "Good"
            base = "Good understanding demonstrated; most key points from the reference answer are addressed."
        elif percentage >= 45:
            performance = "Average"
            base = "Partially covers the reference answer, but several key concepts need deeper explanation."
        elif percentage > 0:
            performance = "Needs Improvement"
            base = "Answer has low alignment with the teacher's reference answer. Review the core topic carefully."
        else:
            performance = "Needs Improvement"
            base = "No relevant answer matching the teacher's reference criteria was detected."

        details = [base]
        if matched:
            details.append("Covered key concepts: " + ", ".join(matched[:6]) + ".")
        if missing and percentage < 92:
            details.append("Could include: " + ", ".join(missing[:5]) + ".")

        return {
            "performance": performance,
            "similarity": similarity,
            "marks": final_marks,
            "suggestion": " ".join(details),
        }
