import hashlib
import os
import sys
import uuid

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import pandas as pd
import streamlit as st

from modules.ai_grader import AIGrader
from modules.assignment import Assignment
from modules.database import Database
from modules.document_processor import DocumentProcessor
from modules.feedback_generator import FeedbackGenerator
from modules.report_generator import ReportGenerator
from modules.result_manager import ResultManager
from modules.rubric import Rubric
from modules.submission import StudentSubmission

st.set_page_config(
    page_title="AI Assignment Grading System",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        padding: 0.85rem 1rem;
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_batch_from_db(batch_id):
    """Reconstructs batch evaluation summaries from SQLite records."""
    db = Database()
    try:
        rows = db.get_detailed_results(batch_id)
    finally:
        db.close()

    if not rows:
        return []

    grouped = {}
    for row in rows:
        sub_key = row["submission_id"] or f"{row['student_name']}|{row['registration_number']}|{row['id']}"
        if sub_key not in grouped:
            grouped[sub_key] = {
                "submission_id": sub_key,
                "student_name": row["student_name"] or "Unknown Student",
                "registration_number": row["registration_number"] or "Not Provided",
                "file_name": row["file_name"] or "-",
                "assignment_title": row["assignment_title"] or "",
                "total_obtained": 0.0,
                "total_possible": 0.0,
                "similarities": [],
                "details_warning": False,
                "evaluation_results": [],
            }
        entry = grouped[sub_key]
        q_max = float(row["max_marks"] or 0.0)
        entry["total_obtained"] = round(entry["total_obtained"] + float(row["final_marks"] or 0.0), 2)
        entry["total_possible"] = round(entry["total_possible"] + q_max, 2)
        entry["similarities"].append(float(row["similarity"] or 0.0))
        entry["evaluation_results"].append({
            "question": row["question"],
            "max_marks": q_max,
            "student_answer": "",
            "reference_answer": "",
            "feedback": row["feedback"] or "",
            "performance": row["performance"] or "",
            "grading_result": {
                "similarity": float(row["similarity"] or 0.0),
                "similarity_marks": float(row["nlp_marks"] or 0.0),
                "ml_marks": float(row["ml_marks"] or 0.0) if row["ml_marks"] is not None else 0.0,
                "final_marks": float(row["final_marks"] or 0.0),
                "matched_concepts": [],
                "missing_concepts": [],
            },
        })

    results_list = []
    for entry in grouped.values():
        sims = entry.pop("similarities")
        entry["average_similarity"] = round(sum(sims) / len(sims), 2) if sims else 0.0
        if entry["total_possible"] <= 0 and st.session_state.get("assignment_details"):
            entry["total_possible"] = float(st.session_state.assignment_details.get("total_marks", 0))
        results_list.append(entry)
    return results_list


def init_session_state():
    db = Database()
    try:
        latest_assignment = db.get_latest_assignment()
        batches = db.get_batches_summary()
    finally:
        db.close()

    if "assignment_created" not in st.session_state:
        if latest_assignment and latest_assignment.get("questions"):
            st.session_state.assignment_created = True
            st.session_state.assignment_details = {
                "title": latest_assignment["title"],
                "subject": latest_assignment["subject"],
                "total_marks": latest_assignment["total_marks"],
                "questions": [
                    {"question": q["question"], "marks": q["marks"]}
                    for q in latest_assignment["questions"]
                ],
            }
            st.session_state.assignment_rubric = [
                {
                    "question": q["question"],
                    "description": q["reference_answer"],
                    "marks": q["marks"],
                }
                for q in latest_assignment["questions"]
            ]
            st.session_state.editing_rubric = False
        else:
            st.session_state.assignment_created = False
            st.session_state.editing_rubric = True

    if "editing_rubric" not in st.session_state:
        st.session_state.editing_rubric = not st.session_state.assignment_created

    if "latest_batch_id" not in st.session_state:
        st.session_state.latest_batch_id = batches[0]["batch_id"] if batches else None

    if "latest_batch_evaluation" not in st.session_state:
        if st.session_state.latest_batch_id:
            st.session_state.latest_batch_evaluation = load_batch_from_db(
                st.session_state.latest_batch_id
            )
        else:
            st.session_state.latest_batch_evaluation = []

    if "uploader_key_counter" not in st.session_state:
        st.session_state.uploader_key_counter = 0


init_session_state()

# -------------------------------------------------------------------------
# Sidebar Navigation & Records Management
# -------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Workspace")

    db_side = Database()
    try:
        saved_assignments = db_side.get_all_assignments()
        saved_batches = db_side.get_batches_summary()
    finally:
        db_side.close()

    if saved_assignments:
        st.markdown("**Saved Rubrics**")
        assignment_options = {
            f"{a['title']} ({int(a['total_marks']) if float(a['total_marks']).is_integer() else a['total_marks']} marks)": a
            for a in saved_assignments
        }
        selected_label = st.selectbox(
            "Select saved rubric",
            options=list(assignment_options.keys()),
            label_visibility="collapsed",
        )
        if st.button("Load Rubric", use_container_width=True):
            chosen = assignment_options[selected_label]
            st.session_state.assignment_details = {
                "title": chosen["title"],
                "subject": chosen["subject"],
                "total_marks": chosen["total_marks"],
                "questions": [
                    {"question": q["question"], "marks": q["marks"]}
                    for q in chosen["questions"]
                ],
            }
            st.session_state.assignment_rubric = [
                {
                    "question": q["question"],
                    "description": q["reference_answer"],
                    "marks": q["marks"],
                }
                for q in chosen["questions"]
            ]
            st.session_state.assignment_created = True
            st.session_state.editing_rubric = False
            st.rerun()
        st.divider()

    st.markdown("**Grading Batches**")
    if st.button("New Upload Batch", use_container_width=True):
        st.session_state.latest_batch_evaluation = []
        st.session_state.latest_batch_id = None
        st.session_state.uploader_key_counter += 1
        st.rerun()

    if saved_batches:
        batch_labels = {}
        for idx, b in enumerate(saved_batches, start=1):
            t_str = b["graded_at"][:16] if b["graded_at"] else "Saved"
            label = f"Batch {len(saved_batches) - idx + 1}: {b['assignment_title']} ({b['submission_count']} files, {t_str})"
            batch_labels[label] = b["batch_id"]

        chosen_batch_label = st.selectbox(
            "Previous batches",
            options=list(batch_labels.keys()),
        )
        if st.button("Load Batch", use_container_width=True):
            target_bid = batch_labels[chosen_batch_label]
            st.session_state.latest_batch_id = target_bid
            st.session_state.latest_batch_evaluation = load_batch_from_db(target_bid)
            st.rerun()
    else:
        st.caption("No saved grading batches.")

    st.divider()
    st.markdown("**Database**")
    if st.button("Clear All Grading Records", use_container_width=True):
        st.session_state.confirm_clear = True

    if st.session_state.get("confirm_clear", False):
        st.warning("Delete all stored grading records? This cannot be undone.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Confirm", use_container_width=True, type="primary"):
                db_clear = Database()
                db_clear.clear_results()
                db_clear.close()
                st.session_state.confirm_clear = False
                st.session_state.latest_batch_evaluation = []
                st.session_state.latest_batch_id = None
                st.rerun()
        with c2:
            if st.button("Cancel", use_container_width=True):
                st.session_state.confirm_clear = False
                st.rerun()


# -------------------------------------------------------------------------
# Main Page Header
# -------------------------------------------------------------------------
st.title("AI Assignment Grading System")
st.caption("Teacher Dashboard — Rubric Configuration, Automated PDF/DOCX Extraction, and Evaluation")
st.divider()

# -------------------------------------------------------------------------
# Section 1: Assignment & Reference Rubric
# -------------------------------------------------------------------------
st.subheader("1. Assignment Rubric")

if st.session_state.assignment_created and not st.session_state.editing_rubric:
    details = st.session_state.assignment_details
    rubric_list = st.session_state.assignment_rubric
    tot_m = details["total_marks"]
    tot_m_disp = int(tot_m) if float(tot_m).is_integer() else tot_m

    with st.container(border=True):
        info_c1, info_c2, info_c3, info_c4 = st.columns([3, 2, 1.2, 1.2])
        info_c1.markdown(f"**Assignment Title**<br>{details['title']}", unsafe_allow_html=True)
        info_c2.markdown(f"**Course / Subject**<br>{details.get('subject', 'General')}", unsafe_allow_html=True)
        info_c3.markdown(f"**Questions**<br>{len(details['questions'])}", unsafe_allow_html=True)
        info_c4.markdown(f"**Total Marks**<br>{tot_m_disp}", unsafe_allow_html=True)

        st.write("")
        btn_c1, btn_c2, _ = st.columns([1.4, 1.5, 4.5])
        with btn_c1:
            if st.button("Edit Rubric", use_container_width=True):
                st.session_state.editing_rubric = True
                st.session_state.rubric_mode = "edit"
                st.rerun()
        with btn_c2:
            if st.button("New Assignment", use_container_width=True):
                st.session_state.editing_rubric = True
                st.session_state.rubric_mode = "new"
                st.rerun()

        with st.expander("View Configured Questions and Reference Answers"):
            for idx, r_item in enumerate(rubric_list, start=1):
                st.markdown(f"**Question {idx} ({r_item['marks']} marks):** {r_item['question']}")
                st.text_area(
                    f"Reference Answer {idx}",
                    value=r_item["description"],
                    height=100,
                    disabled=True,
                    key=f"preview_ref_{idx}",
                )
else:
    is_edit_mode = (
        st.session_state.get("rubric_mode") == "edit"
        and st.session_state.get("assignment_details") is not None
    )
    existing_details = st.session_state.get("assignment_details", {}) if is_edit_mode else {}
    existing_rubric = st.session_state.get("assignment_rubric", []) if is_edit_mode else []

    with st.container(border=True):
        meta_col1, meta_col2, meta_col3 = st.columns([2.5, 2, 1.2])
        with meta_col1:
            assignment_title = st.text_input(
                "Assignment Title",
                value=existing_details.get("title", ""),
                placeholder="e.g., Assignment 03 - Responsible Citizenship",
            )
        with meta_col2:
            assignment_subject = st.text_input(
                "Course / Subject",
                value=existing_details.get("subject", ""),
                placeholder="e.g., Civics & Community Engagement",
            )
        with meta_col3:
            default_q_count = len(existing_rubric) if existing_rubric else 1
            question_count = st.number_input(
                "Number of Questions",
                min_value=1,
                max_value=20,
                value=default_q_count,
                step=1,
            )

        assignment_questions = []
        for i in range(int(question_count)):
            prev_q = existing_rubric[i]["question"] if i < len(existing_rubric) else ""
            prev_ref = existing_rubric[i]["description"] if i < len(existing_rubric) else ""
            prev_marks = int(existing_rubric[i]["marks"]) if i < len(existing_rubric) else 10

            st.markdown(f"**Question {i + 1}**")
            q_head_col, q_mark_col = st.columns([4, 1.2])
            with q_head_col:
                question = st.text_input(
                    f"Prompt (Question {i + 1})",
                    value=prev_q,
                    placeholder="Enter question statement",
                    key=f"q_input_{i}_{is_edit_mode}",
                )
            with q_mark_col:
                marks = st.number_input(
                    f"Maximum Marks (Q{i + 1})",
                    min_value=1,
                    max_value=100,
                    value=prev_marks,
                    key=f"q_marks_{i}_{is_edit_mode}",
                )

            reference_answer = st.text_area(
                f"Reference Answer (Question {i + 1})",
                value=prev_ref,
                height=125,
                placeholder="Enter the teacher's reference answer or marking criteria...",
                key=f"q_ref_{i}_{is_edit_mode}",
            )

            assignment_questions.append({
                "question": question,
                "reference_answer": reference_answer,
                "marks": marks,
            })

        live_total = sum(item["marks"] for item in assignment_questions)
        act_col1, act_col2, _ = st.columns([1.8, 1.2, 4])
        with act_col1:
            save_clicked = st.button(
                f"Save Rubric ({live_total} Marks)",
                type="primary",
                use_container_width=True,
            )
        with act_col2:
            if st.session_state.assignment_created:
                if st.button("Cancel", use_container_width=True):
                    st.session_state.editing_rubric = False
                    st.rerun()

        if save_clicked:
            if not assignment_title.strip():
                st.error("Assignment Title is required.")
            elif any(
                not item["question"].strip() or not item["reference_answer"].strip()
                for item in assignment_questions
            ):
                st.error("Please provide both a question statement and a reference answer for every question.")
            else:
                subj = assignment_subject.strip() or "General"
                assignment_obj = Assignment(assignment_title.strip(), subj, live_total)
                rubric_obj = Rubric()

                for item in assignment_questions:
                    assignment_obj.add_question(item["question"].strip(), item["marks"])
                    rubric_obj.add_criteria(
                        item["question"].strip(),
                        item["reference_answer"].strip(),
                        item["marks"],
                    )

                db_save = Database()
                try:
                    db_save.save_assignment(
                        assignment_title.strip(),
                        subj,
                        live_total,
                        [
                            {
                                "question": item["question"].strip(),
                                "reference_answer": item["reference_answer"].strip(),
                                "marks": item["marks"],
                            }
                            for item in assignment_questions
                        ],
                    )
                finally:
                    db_save.close()

                st.session_state.assignment_details = assignment_obj.get_details()
                st.session_state.assignment_rubric = rubric_obj.get_rubric()
                st.session_state.assignment_created = True
                st.session_state.editing_rubric = False
                st.rerun()


# -------------------------------------------------------------------------
# Section 2: Upload & Batch Evaluation
# -------------------------------------------------------------------------
if st.session_state.assignment_created:
    st.divider()
    st.subheader("2. Student Submissions")

    with st.container(border=True):
        uploaded_files = st.file_uploader(
            "Select student submissions (PDF or DOCX). Student Name, Enrollment Number, and Answers are extracted automatically.",
            type=["pdf", "docx"],
            accept_multiple_files=True,
            key=f"student_assignment_upload_{st.session_state.uploader_key_counter}",
        )

        skip_exact_duplicates = st.checkbox(
            "Skip identical duplicate files within the same batch",
            value=True,
        )

        if uploaded_files:
            st.caption(f"{len(uploaded_files)} file(s) selected.")

            if st.button("Grade Submissions", type="primary"):
                processor = DocumentProcessor()
                grader = AIGrader()
                feedback_generator = FeedbackGenerator()
                all_results = []
                failed_files = []
                skipped_duplicates = []
                seen_file_hashes = {}

                batch_id = uuid.uuid4().hex
                upload_folder = os.path.join(PROJECT_ROOT, "data", "uploads")
                os.makedirs(upload_folder, exist_ok=True)

                progress_bar = st.progress(0, text="Starting batch evaluation...")
                database = None

                try:
                    database = Database()
                    questions = st.session_state.assignment_details["questions"]
                    rubric_items = st.session_state.assignment_rubric
                    active_title = st.session_state.assignment_details["title"]
                    total_files = len(uploaded_files)

                    for file_idx, uploaded_file in enumerate(uploaded_files, start=1):
                        progress_bar.progress(
                            (file_idx - 1) / total_files,
                            text=f"Evaluating {file_idx} of {total_files}: {uploaded_file.name}",
                        )
                        try:
                            raw_bytes = uploaded_file.getvalue()
                            file_hash = hashlib.md5(raw_bytes).hexdigest()

                            if skip_exact_duplicates and file_hash in seen_file_hashes:
                                skipped_duplicates.append(
                                    f"{uploaded_file.name} (duplicate of {seen_file_hashes[file_hash]})"
                                )
                                continue
                            seen_file_hashes[file_hash] = uploaded_file.name

                            extension = os.path.splitext(uploaded_file.name)[1].lower()
                            unique_name = f"{uuid.uuid4().hex}{extension}"
                            file_path = os.path.join(upload_folder, unique_name)

                            with open(file_path, "wb") as out_f:
                                out_f.write(raw_bytes)

                            if extension == ".pdf":
                                extracted_text = processor.extract_pdf(file_path)
                            else:
                                extracted_text = processor.extract_docx(file_path)

                            if not extracted_text or not extracted_text.strip():
                                failed_files.append(
                                    f"{uploaded_file.name}: No readable text could be extracted."
                                )
                                continue

                            student_details = processor.extract_student_details(
                                extracted_text,
                                file_name=uploaded_file.name,
                            )

                            raw_name = student_details["student_name"]
                            raw_enrollment = student_details["registration_number"]
                            details_warning = False

                            if not raw_name:
                                stem_fallback = os.path.splitext(uploaded_file.name)[0][:28]
                                student_name = f"Unlabelled ({stem_fallback})"
                                details_warning = True
                            else:
                                student_name = raw_name

                            if not raw_enrollment:
                                enrollment = "Not Found"
                                details_warning = True
                            else:
                                enrollment = raw_enrollment

                            student_answers = processor.extract_answers(
                                extracted_text,
                                questions,
                            )

                            submission_id = uuid.uuid4().hex
                            submission = StudentSubmission(
                                student_name,
                                enrollment,
                                active_title,
                            )
                            result_manager = ResultManager()
                            evaluation_results = []

                            for q_idx, q_item in enumerate(questions):
                                question_text = q_item["question"]
                                student_answer = student_answers[q_idx] if q_idx < len(student_answers) else ""
                                question_marks = float(q_item["marks"])
                                reference_answer = rubric_items[q_idx]["description"]

                                submission.add_answer(question_text, student_answer)

                                grading_result = grader.grade_answer(
                                    student_answer,
                                    reference_answer,
                                    question_marks,
                                    question=question_text,
                                )

                                feedback = feedback_generator.generate_feedback(
                                    grading_result,
                                    question_marks,
                                )

                                result_manager.add_result(
                                    student_name,
                                    enrollment,
                                    question_text,
                                    grading_result,
                                    feedback,
                                    max_marks=question_marks,
                                    submission_id=submission_id,
                                    file_name=uploaded_file.name,
                                    assignment_title=active_title,
                                )

                                evaluation_results.append({
                                    "question": question_text,
                                    "max_marks": question_marks,
                                    "student_answer": student_answer,
                                    "reference_answer": reference_answer,
                                    "feedback": feedback["suggestion"],
                                    "performance": feedback["performance"],
                                    "grading_result": grading_result,
                                })

                            for db_row in result_manager.get_results():
                                database.save_result(db_row, batch_id)

                            total_obtained = round(
                                sum(item["grading_result"]["final_marks"] for item in evaluation_results),
                                2,
                            )
                            total_possible = round(
                                sum(item["max_marks"] for item in evaluation_results),
                                2,
                            )
                            avg_sim = round(
                                sum(item["grading_result"]["similarity"] for item in evaluation_results)
                                / max(1, len(evaluation_results)),
                                2,
                            )

                            all_results.append({
                                "submission_id": submission_id,
                                "student_name": student_name,
                                "registration_number": enrollment,
                                "file_name": uploaded_file.name,
                                "assignment_title": active_title,
                                "total_obtained": total_obtained,
                                "total_possible": total_possible,
                                "average_similarity": avg_sim,
                                "details_warning": details_warning,
                                "evaluation_results": evaluation_results,
                            })

                        except Exception as file_err:
                            failed_files.append(f"{uploaded_file.name}: {file_err}")

                    progress_bar.progress(1.0, text="Evaluation complete.")
                    st.session_state.latest_batch_evaluation = all_results
                    st.session_state.latest_batch_id = batch_id

                except Exception as batch_err:
                    st.error(f"Batch evaluation error: {batch_err}")
                finally:
                    if database is not None:
                        database.close()

                if all_results:
                    st.success(f"Graded {len(all_results)} submission(s).")
                if skipped_duplicates:
                    st.info(
                        f"Skipped {len(skipped_duplicates)} duplicate file(s): "
                        + ", ".join(skipped_duplicates)
                    )
                if failed_files:
                    st.warning("The following files could not be processed:")
                    for msg in failed_files:
                        st.write(f"- {msg}")


# -------------------------------------------------------------------------
# Section 3: Grading Results, Reports & Breakdown
# -------------------------------------------------------------------------
if st.session_state.latest_batch_evaluation:
    st.divider()
    st.subheader("3. Evaluation Results")

    batch_results = st.session_state.latest_batch_evaluation
    total_possible_batch = float(batch_results[0]["total_possible"] or 1.0)

    total_graded = len(batch_results)
    avg_obtained = sum(s["total_obtained"] for s in batch_results) / total_graded
    avg_pct = (avg_obtained / total_possible_batch) * 100.0 if total_possible_batch > 0 else 0.0
    highest_obtained = max(s["total_obtained"] for s in batch_results)
    passing_count = sum(
        1
        for s in batch_results
        if total_possible_batch > 0 and (s["total_obtained"] / total_possible_batch) >= 0.50
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Submissions Graded", total_graded)
    k2.metric("Average Score", f"{avg_obtained:.2f} / {total_possible_batch:g}")
    k3.metric("Average Percentage", f"{avg_pct:.1f}%")
    k4.metric("Highest Score", f"{highest_obtained:.2f} / {total_possible_batch:g}")

    summary_rows = []
    for idx, student in enumerate(batch_results, start=1):
        tot = float(student["total_possible"] or 0.0)
        obt = float(student["total_obtained"] or 0.0)
        pct = round((obt / tot) * 100.0, 1) if tot > 0 else 0.0
        if pct >= 80:
            standing = "Excellent"
        elif pct >= 65:
            standing = "Good"
        elif pct >= 45:
            standing = "Average"
        else:
            standing = "Needs Improvement"

        summary_rows.append({
            "S.No": idx,
            "Student Name": student["student_name"],
            "Enrollment No.": student["registration_number"],
            "File Name": student.get("file_name", "-"),
            "Similarity (%)": round(float(student.get("average_similarity", pct)), 1),
            "Obtained Marks": obt,
            "Total Marks": tot,
            "Percentage (%)": pct,
            "Standing": standing,
        })

    summary_df = pd.DataFrame(summary_rows)

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Similarity (%)": st.column_config.NumberColumn("Similarity (%)", format="%.1f%%"),
            "Obtained Marks": st.column_config.NumberColumn("Obtained Marks", format="%.2f"),
            "Total Marks": st.column_config.NumberColumn("Total Marks", format="%.0f"),
            "Percentage (%)": st.column_config.NumberColumn("Percentage (%)", format="%.1f%%"),
        },
    )

    report_folder = os.path.join(PROJECT_ROOT, "data", "reports")
    os.makedirs(report_folder, exist_ok=True)
    report_path = os.path.join(report_folder, "grading_report.pdf")

    active_title_rep = (
        batch_results[0].get("assignment_title")
        or (st.session_state.get("assignment_details") or {}).get("title")
        or "Assignment Evaluation"
    )
    active_subj_rep = (st.session_state.get("assignment_details") or {}).get("subject", "")

    report_generator = ReportGenerator()
    report_generator.generate_report(
        batch_results,
        report_path,
        total_possible=total_possible_batch,
        assignment_title=active_title_rep,
        subject=active_subj_rep,
    )

    dl_col1, dl_col2, _ = st.columns([1.6, 1.6, 3.8])
    with dl_col1:
        with open(report_path, "rb") as pdf_file:
            st.download_button(
                "Download PDF Report",
                data=pdf_file.read(),
                file_name=f"{active_title_rep.replace(' ', '_')}_Grading_Report.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
    with dl_col2:
        csv_bytes = summary_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Download CSV Marks Sheet",
            data=csv_bytes,
            file_name=f"{active_title_rep.replace(' ', '_')}_Marks_Sheet.csv",
            mime="text/csv",
            use_container_width=True,
        )

    flagged_count = sum(1 for s in batch_results if s.get("details_warning"))
    if flagged_count > 0:
        st.warning(
            f"{flagged_count} submission(s) lacked an explicit Name or Enrollment header and were assigned fallback identifiers. You can edit them in the 'Edit Student Details' tab below."
        )

    st.write("")
    tab_details, tab_chart, tab_edit = st.tabs([
        "Per-Student Breakdown",
        "Score Distribution",
        "Edit Student Details",
    ])

    with tab_details:
        for idx, student in enumerate(batch_results, start=1):
            header_lbl = (
                f"{idx}. {student['student_name']} ({student['registration_number']}) — "
                f"{student['total_obtained']:.2f} / {student['total_possible']:g} marks "
                f"({student.get('average_similarity', 0):.1f}% similarity) | File: {student.get('file_name', '-')}"
            )
            with st.expander(header_lbl, expanded=(len(batch_results) == 1)):
                for q_i, ev in enumerate(student["evaluation_results"], start=1):
                    gr = ev["grading_result"]
                    st.markdown(
                        f"**Question {q_i}:** {ev['question']}  \n"
                        f"**Score:** `{gr['final_marks']:.2f} / {ev['max_marks']:g}` "
                        f"(Similarity: `{gr['similarity']:.1f}%` | NLP Score: `{gr['similarity_marks']:.2f}` | ML Score: `{gr['ml_marks']:.2f}`)"
                    )
                    if ev.get("feedback"):
                        st.markdown(f"**Feedback ({ev.get('performance', '')}):** {ev['feedback']}")

                    matched_c = gr.get("matched_concepts") or []
                    missing_c = gr.get("missing_concepts") or []
                    if matched_c:
                        st.caption("Matched Reference Concepts: " + ", ".join(matched_c))
                    if missing_c:
                        st.caption("Missing / Expandable Concepts: " + ", ".join(missing_c))

                    if ev.get("student_answer") or ev.get("reference_answer"):
                        ans_c1, ans_c2 = st.columns(2)
                        with ans_c1:
                            st.caption("Extracted Student Answer")
                            st.text_area(
                                f"Student Answer Q{q_i}",
                                value=ev.get("student_answer") or "(No answer extracted)",
                                height=150,
                                disabled=True,
                                label_visibility="collapsed",
                                key=f"stu_ans_{student['submission_id']}_{q_i}",
                            )
                        with ans_c2:
                            st.caption("Teacher Reference Answer")
                            st.text_area(
                                f"Reference Answer Q{q_i}",
                                value=ev.get("reference_answer") or "",
                                height=150,
                                disabled=True,
                                label_visibility="collapsed",
                                key=f"ref_ans_{student['submission_id']}_{q_i}",
                            )
                    if q_i < len(student["evaluation_results"]):
                        st.divider()

    with tab_chart:
        chart_df = pd.DataFrame({
            "Student": [
                f"{s['student_name']} ({s['registration_number']})"
                for s in batch_results
            ],
            "Obtained Marks": [s["total_obtained"] for s in batch_results],
        }).set_index("Student")
        st.bar_chart(chart_df, height=320)

    with tab_edit:
        st.caption("Correct any extracted student names or enrollment numbers below and save directly to the database.")
        edit_df = pd.DataFrame([
            {
                "submission_id": s["submission_id"],
                "File Name": s.get("file_name", "-"),
                "Student Name": s["student_name"],
                "Enrollment No.": s["registration_number"],
            }
            for s in batch_results
        ])
        edited_identities = st.data_editor(
            edit_df,
            hide_index=True,
            use_container_width=True,
            disabled=["submission_id", "File Name"],
            column_config={"submission_id": None},
            key="identity_editor",
        )
        if st.button("Save Updated Details"):
            db_upd = Database()
            try:
                for row_idx, edited_row in edited_identities.iterrows():
                    new_name = str(edited_row["Student Name"]).strip() or "Unknown Student"
                    new_enr = str(edited_row["Enrollment No."]).strip() or "Not Provided"
                    sub_id = batch_results[row_idx]["submission_id"]
                    batch_results[row_idx]["student_name"] = new_name
                    batch_results[row_idx]["registration_number"] = new_enr
                    batch_results[row_idx]["details_warning"] = False
                    db_upd.update_student_identity(sub_id, new_name, new_enr)
            finally:
                db_upd.close()
            st.success("Student records updated.")
            st.rerun()
