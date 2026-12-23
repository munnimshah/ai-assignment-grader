import os
import re
import pymupdf
from docx import Document


class DocumentProcessor:
    """Extracts text, student identity metadata, and per-question answers from PDF and DOCX submissions."""

    STOP_FIELD_LABELS = (
        r"(?:Enrollment|Enrolment|Enrollement|Enroll|Registration|Reg\.?\s*(?:No|Number|ID|#)|"
        r"Roll\s*(?:No|Number|#)|Student\s*ID|CMS\s*ID|ERP(?:\s*ID)?|Class|Section|Semester|"
        r"Batch|Department|Program|Degree|Subject|Course|Teacher|Instructor|Lecturer|Professor|"
        r"Supervisor|Submitted\s*To|Evaluated\s*By|Date)\b"
    )

    NON_NAME_KEYWORDS = {
        "university", "campus", "department", "faculty", "institute", "college", "school",
        "assignment", "journal", "lab", "quiz", "project", "report", "paper", "exam",
        "midterm", "final", "question", "answer", "solution", "task", "exercise",
        "civics", "community", "engagement", "citizenship", "structures", "algorithm",
        "algorithms", "artificial", "intelligence", "computer", "science", "software",
        "engineering", "semester", "section", "class", "enrollment", "enrolment",
        "enrollement", "registration", "submitted", "teacher", "instructor", "subject",
        "course", "islamabad", "karachi", "lahore", "bahria", "comsats", "nust", "fast",
    }

    TEACHER_PREFIX_PATTERN = re.compile(
        r"^\s*(?:Ms\.?|Miss|Mrs\.?|Ma['\u2019]?am|Madam|Sir|Dr\.?|Prof\.?|Professor|Lecturer|Engr\.?)\b",
        re.IGNORECASE,
    )

    UNIVERSITY_ID_PATTERNS = [
        r"\b\d{2}-\d{5,7}-\d{2,4}\b",
        r"\b(?:FA|SP|SU)\d{2}-[A-Za-z]{2,6}-\d{2,4}\b",
        r"\b\d{2}[A-Za-z]-\d{3,5}\b",
        r"\b\d{4}-[A-Za-z]{2,6}-\d{1,5}\b",
        r"\b[A-Za-z]{2,6}-\d{2,4}-\d{2,5}\b",
    ]

    QUESTION_STOPWORDS = {
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "what",
        "when", "where", "which", "how", "why", "who", "write", "explain", "describe",
        "discuss", "define", "give", "brief", "detailed", "note", "about", "following",
        "important", "using", "program",
    }

    def __init__(self):
        self._ocr_engine = None
        self._ocr_checked = False

    def _get_ocr_engine(self):
        if not self._ocr_checked:
            self._ocr_checked = True
            try:
                from rapidocr_onnxruntime import RapidOCR
                self._ocr_engine = RapidOCR()
            except Exception:
                self._ocr_engine = None
        return self._ocr_engine

    def extract_pdf(self, file_path):
        text_parts = []
        pdf_document = pymupdf.open(file_path)
        try:
            for page in pdf_document:
                page_text = page.get_text("text") or ""
                if len(page_text.strip()) < 25 and len(page.get_images()) > 0:
                    ocr_text = self._ocr_pdf_page(page)
                    if len(ocr_text.strip()) > len(page_text.strip()):
                        page_text = ocr_text
                text_parts.append(page_text)
        finally:
            pdf_document.close()
        return "\n".join(text_parts)

    def _ocr_pdf_page(self, page):
        ocr_engine = self._get_ocr_engine()
        if ocr_engine is None:
            return ""
        try:
            pix = page.get_pixmap(dpi=180, alpha=False)
            png_bytes = pix.tobytes("png")
            ocr_result, _ = ocr_engine(png_bytes)
            if not ocr_result:
                return ""
            return "\n".join(item[1] for item in ocr_result if len(item) > 1 and item[1])
        except Exception:
            return ""

    def extract_docx(self, file_path):
        document = Document(file_path)
        parts = []

        for section in document.sections:
            header = section.header
            if header:
                for p in header.paragraphs:
                    if p.text.strip():
                        parts.append(p.text)

        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                parts.append(paragraph.text)

        for table in document.tables:
            for row in table.rows:
                seen_cells = set()
                row_cells = []
                for cell in row.cells:
                    tc_id = id(cell._tc)
                    if tc_id in seen_cells:
                        continue
                    seen_cells.add(tc_id)
                    cell_text = "\n".join(
                        line.strip() for line in cell.text.splitlines() if line.strip()
                    )
                    if cell_text:
                        row_cells.append(cell_text)
                if row_cells:
                    parts.append("\n".join(row_cells))

        return "\n".join(parts) + "\n"

    def _clean_enrollment(self, raw_value):
        if not raw_value:
            return ""
        cleaned = raw_value.strip().strip(".,:;()[]{}|\"'")
        # Must contain at least one digit to be a genuine enrollment / roll ID
        if not any(ch.isdigit() for ch in cleaned):
            return ""
        if len(cleaned) < 2 or len(cleaned) > 30:
            return ""
        return cleaned

    def _clean_student_name(self, raw_value):
        if not raw_value:
            return ""
        value = raw_value.strip()
        # Cut off if another metadata field starts on the same line
        value = re.split(r"\s+" + self.STOP_FIELD_LABELS, value, maxsplit=1, flags=re.IGNORECASE)[0]
        # Strip inline enrollment IDs in parentheses or after dashes
        for id_pat in self.UNIVERSITY_ID_PATTERNS:
            value = re.sub(r"\(\s*" + id_pat + r"\s*\)", "", value)
            value = re.sub(r"\s*[-|]\s*" + id_pat + r".*$", "", value)
        value = re.sub(r"\s+", " ", value).strip(" .,:;-_|/\\()[]{}\"'")
        return value

    def _is_valid_student_name(self, candidate, allow_honorific=False):
        if not candidate:
            return False
        candidate = candidate.strip()
        if len(candidate) < 2 or len(candidate) > 60:
            return False
        alpha_chars = sum(ch.isalpha() for ch in candidate)
        digit_chars = sum(ch.isdigit() for ch in candidate)
        if alpha_chars < 2 or digit_chars > 0:
            return False
        if not allow_honorific and self.TEACHER_PREFIX_PATTERN.search(candidate):
            return False
        words = re.findall(r"[A-Za-z']+", candidate)
        if not words or len(words) > 6:
            return False
        lower_words = {w.lower() for w in words}
        if lower_words & self.NON_NAME_KEYWORDS:
            return False
        if re.match(r"^(?:bs|ms|bsc|msc|phd|fall|spring|summer)\b", candidate, re.IGNORECASE):
            return False
        return True

    def extract_student_details(self, text, file_name=""):
        header_text = text[:3500] if text else ""
        lines = [ln.strip() for ln in header_text.splitlines() if ln.strip()]

        enrollment_number = self._extract_enrollment(header_text, lines, file_name)
        student_name = self._extract_name(header_text, lines, enrollment_number, file_name)

        return {
            "student_name": student_name,
            "registration_number": enrollment_number,
        }

    def _extract_enrollment(self, header_text, lines, file_name=""):
        # 1. Explicit inline label (with or without colon/dash, e.g. "Enrollment: 00-000000-038", "Enrollment No. 00-000000-002")
        inline_patterns = [
            r"(?:Enrollment|Enrolment|Enrollement|Enroll|Registration|Reg\.?)\s*(?:Number|No\.?|ID|#)?\s*[:=\-\s]\s*([A-Za-z0-9][A-Za-z0-9/_-]{1,25})",
            r"(?:Roll\s*(?:Number|No\.?|#)|Student\s*ID|CMS\s*ID|ERP(?:\s*ID)?|Seat\s*(?:Number|No\.?))\s*[:=\-\s]\s*([A-Za-z0-9][A-Za-z0-9/_-]{1,25})",
        ]
        for pat in inline_patterns:
            for match in re.finditer(pat, header_text, re.IGNORECASE):
                candidate = self._clean_enrollment(match.group(1))
                if candidate:
                    return candidate

        # 2. Multi-line cover page / table cell label on one line, ID on next line
        label_only_re = re.compile(
            r"^(?:Enrollment|Enrolment|Enrollement|Enroll|Registration|Reg\.?|Roll|Student\s*ID|CMS\s*ID|ERP(?:\s*ID)?)"
            r"(?:\s*(?:Number|No\.?|ID|#))?\s*[:.\-]?\s*$",
            re.IGNORECASE,
        )
        for idx, line in enumerate(lines):
            if label_only_re.match(line):
                for look_ahead in lines[idx + 1 : idx + 3]:
                    token_match = re.match(r"^([A-Za-z0-9][A-Za-z0-9/_-]{1,25})\.?$", look_ahead)
                    if token_match:
                        candidate = self._clean_enrollment(token_match.group(1))
                        if candidate:
                            return candidate

        # 3. Direct University Enrollment ID format scan on first page / header
        for id_pat in self.UNIVERSITY_ID_PATTERNS:
            id_match = re.search(id_pat, header_text)
            if id_match:
                candidate = self._clean_enrollment(id_match.group(0))
                if candidate:
                    return candidate

        # 4. Filename fallback
        if file_name:
            stem = os.path.splitext(os.path.basename(file_name))[0]
            if not re.fullmatch(r"[0-9a-fA-F]{32}", stem):
                for id_pat in self.UNIVERSITY_ID_PATTERNS:
                    id_match = re.search(id_pat, stem)
                    if id_match:
                        candidate = self._clean_enrollment(id_match.group(0))
                        if candidate:
                            return candidate

        return ""

    def _extract_name(self, header_text, lines, enrollment_number="", file_name=""):
        # 1. Explicit same-line label with separator ("Name: ...", "Student Name - ...", "Submitted by: ...")
        same_line_patterns = [
            r"(?:^|\n)\s*(?:Student(?:'s)?\s*Name|Candidate\s*Name|Full\s*Name|Name\s+of\s+Student|Name)\s*[:=\-]\s*([^\r\n]+)",
            r"(?:^|\n)\s*(?:Submitted\s*By|Prepared\s*By|Presented\s*By|Written\s*By|Done\s*By|Author)\s*[:=\-]\s*([^\r\n]+)",
        ]
        for pat in same_line_patterns:
            for match in re.finditer(pat, header_text, re.IGNORECASE):
                candidate = self._clean_student_name(match.group(1))
                if self._is_valid_student_name(candidate, allow_honorific=True):
                    return candidate

        # 2. Multi-line cover page / table block ("Submitted by" or "Student Name" or "Name" on its own line)
        multiline_label_re = re.compile(
            r"^(?:Submitted\s*By|Prepared\s*By|Presented\s*By|Written\s*By|Done\s*By|"
            r"Student(?:'s)?\s*Name|Candidate\s*Name|Full\s*Name|Author|Name)\s*[:.\-]?\s*$",
            re.IGNORECASE,
        )
        teacher_label_re = re.compile(
            r"^(?:Submitted\s*To|Teacher|Instructor|Lecturer|Professor|Supervisor|Evaluated\s*By)\b",
            re.IGNORECASE,
        )
        for idx, line in enumerate(lines):
            if multiline_label_re.match(line):
                for next_line in lines[idx + 1 : idx + 3]:
                    if teacher_label_re.match(next_line):
                        break
                    candidate = self._clean_student_name(next_line)
                    if self._is_valid_student_name(candidate):
                        return candidate

        # 3. Same-line without colon ("Submitted by Sam Jordan Lee")
        no_colon_patterns = [
            r"^(?:Submitted\s+By|Prepared\s+By|Presented\s+By|Student\s+Name)\s+([A-Za-z][A-Za-z.'\s]{2,50})$",
        ]
        for line in lines[:30]:
            for pat in no_colon_patterns:
                m = re.match(pat, line, re.IGNORECASE)
                if m:
                    candidate = self._clean_student_name(m.group(1))
                    if self._is_valid_student_name(candidate):
                        return candidate

        # 4. Cover-page proximity to Enrollment Number (e.g. Name line directly above/below Enrollment ID)
        if enrollment_number:
            for idx, line in enumerate(lines[:35]):
                if enrollment_number in line:
                    neighbor_indices = [idx - 2, idx - 1, idx + 1, idx + 2]
                    for n_idx in neighbor_indices:
                        if 0 <= n_idx < len(lines):
                            prev_line = lines[n_idx - 1] if n_idx > 0 else ""
                            if teacher_label_re.search(prev_line) or teacher_label_re.search(lines[n_idx]):
                                continue
                            candidate = self._clean_student_name(lines[n_idx])
                            if self._is_valid_student_name(candidate) and len(candidate.split()) >= 2:
                                return candidate

        # 5. Filename fallback (if human-named PDF like "Ali_Ahmed_00-000000-010.pdf")
        if file_name:
            stem = os.path.splitext(os.path.basename(file_name))[0]
            if not re.fullmatch(r"[0-9a-fA-F]{32}", stem):
                cleaned_stem = stem
                for id_pat in self.UNIVERSITY_ID_PATTERNS:
                    cleaned_stem = re.sub(id_pat, " ", cleaned_stem)
                cleaned_stem = re.sub(
                    r"\b(?:assignment|assign|hw|homework|lab|journal|quiz|report|task|no|num|\d+)\b",
                    " ",
                    cleaned_stem,
                    flags=re.IGNORECASE,
                )
                cleaned_stem = re.sub(r"[_\-]+", " ", cleaned_stem)
                cleaned_stem = self._clean_student_name(cleaned_stem)
                if self._is_valid_student_name(cleaned_stem):
                    return cleaned_stem.title()

        return ""

    def _build_flexible_question_regex(self, question_text):
        cleaned = question_text.strip()
        if not cleaned:
            return None
        # Strip trailing punctuation and make whitespace flexible across line breaks
        core = re.sub(r"[.?:;\s]+$", "", cleaned)
        tokens = [re.escape(tok) for tok in core.split() if tok]
        if not tokens:
            return None
        return r"\s+".join(tokens) + r"\s*[.?:;]?"

    def _find_fuzzy_question_line(self, text, question_text):
        words = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9]+", question_text)
            if len(w) >= 4 and w.lower() not in self.QUESTION_STOPWORDS
        ]
        if len(words) < 3:
            return None
        target_set = set(words)
        cursor = 0
        for raw_line in text.splitlines(keepends=True):
            line_stripped = raw_line.strip()
            if 10 <= len(line_stripped) <= max(220, len(question_text) * 2):
                line_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", line_stripped)}
                overlap = len(target_set & line_words) / len(target_set)
                if overlap >= 0.75:
                    return (cursor, cursor + len(raw_line))
            cursor += len(raw_line)
        return None

    def _strip_header_metadata(self, text):
        """Strips leading university cover-page / student metadata lines when extracting an unlabelled body."""
        lines = text.splitlines()
        metadata_line_re = re.compile(
            r"^\s*(?:"
            r"Bahria\s+University|COMSATS|NUST|FAST|University\s+of|"
            r".*\bCampus\b.*\bDepartment\b|Department\s+of\b|Faculty\s+of\b|"
            r"(?:Student(?:'s)?\s*)?Name\s*[:=\-]|"
            r"(?:Enrollment|Enrolment|Enrollement|Registration|Reg\.?|Roll|Student\s*ID|CMS\s*ID)\b.*[:=\-\d]|"
            r"(?:Enrollment|Enrolment|Enrollement|Registration|Roll)\s*(?:No\.?|Number|#)?\s*$|"
            r"Class(?:\s*/\s*Section)?\s*(?:[:=\-]|$)|Section\s*[:=\-]|Semester\s*[:=\-]|"
            r"Teacher\s*[:=\-]|Instructor\s*[:=\-]|Submitted\s*(?:By|To)\b|"
            r"Subject\s*[:=\-]|Course\s*[:=\-]|Date\s*[:=\-]|"
            r"Assignment\s*(?:No\.?|#)?\s*\d+\s*$|Lab\s+Journal\s*(?:No\.?|#)?\s*\d+\s*$"
            r")",
            re.IGNORECASE,
        )

        body_start_idx = 0
        skip_next_value_line = False
        standalone_label_re = re.compile(
            r"^\s*(?:Submitted\s*(?:By|To)|Student\s*Name|Name|Enrollment\s*(?:No\.?|Number)?|"
            r"Registration\s*(?:No\.?|Number)?|Class(?:\s*/\s*Section)?|Semester|Instructor|Teacher)\s*[:.\-]?\s*$",
            re.IGNORECASE,
        )

        max_header_scan = min(len(lines), 32)
        for idx in range(max_header_scan):
            stripped = lines[idx].strip()
            if not stripped:
                continue
            if skip_next_value_line:
                skip_next_value_line = False
                body_start_idx = idx + 1
                continue
            if standalone_label_re.match(stripped):
                skip_next_value_line = True
                body_start_idx = idx + 1
                continue
            if metadata_line_re.match(stripped):
                body_start_idx = idx + 1
                continue
            # Also skip pure ID or short class code lines in the cover block (e.g. "00-000000-002", "BSAI-3A")
            if idx < 20 and (
                any(re.fullmatch(pat, stripped) for pat in self.UNIVERSITY_ID_PATTERNS)
                or re.fullmatch(r"BS\s*[-()]?\s*[A-Za-z]{2,6}(?:\s*[-]\s*\d+[A-Za-z]?)?", stripped, re.IGNORECASE)
            ):
                body_start_idx = idx + 1
                continue
            # Stop stripping once we hit substantial content or code/headings
            if idx >= body_start_idx and (len(stripped) > 55 or stripped.startswith("#include") or re.match(r"^(?:CODE|ANSWER|Introduction)\b", stripped, re.IGNORECASE)):
                break

        cleaned = "\n".join(lines[body_start_idx:]).strip()
        return cleaned if cleaned else text.strip()

    def _clean_extracted_section(self, section, question_num, question_text):
        # Remove leading Question / Task / Answer heading markers
        heading_prefix_patterns = [
            rf"^\s*(?:Question|Ques|Q|Task|Exercise|Problem|Part)\s*(?:No\.?|Number|#)?\s*[:.\-\u2013\u2014]?\s*0?{question_num}\b\s*[:.)\-\u2013\u2014]*\s*",
            rf"^\s*(?:Answer|Ans|Solution|Sol)\s*(?:No\.?|Number|#|\s+to\s+Q(?:uestion)?)?\s*[:.\-\u2013\u2014]?\s*0?{question_num}\b\s*[:.)\-\u2013\u2014]*\s*",
        ]
        for pat in heading_prefix_patterns:
            section = re.sub(pat, "", section, count=1, flags=re.IGNORECASE)

        flex_q = self._build_flexible_question_regex(question_text)
        if flex_q:
            section = re.sub(r"^\s*" + flex_q + r"\s*", "", section, count=1, flags=re.IGNORECASE)

        # Remove standalone leading "ANSWER" / "ANS:" / "SOLUTION:" label
        section = re.sub(
            r"^\s*(?:ANSWER|ANS|SOLUTION)\s*[:.\-\u2013\u2014]?\s*(?:\r?\n|\s+)",
            "",
            section,
            count=1,
            flags=re.IGNORECASE,
        )
        return section.strip()

    def extract_answers(self, text, questions):
        if not text or not text.strip() or not questions:
            return ["" for _ in questions]

        normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")
        positions = []

        for i, item in enumerate(questions):
            num = i + 1
            question_text = item.get("question", "")

            heading_patterns = [
                rf"(?:^|\n)\s*(?:Question|Ques|Q|Task|Exercise|Problem|Part)\s*(?:No\.?|Number|#)?\s*[:.\-\u2013\u2014]?\s*0?{num}\b(?:\s*[:.)\-\u2013\u2014])?",
                rf"\b(?:Question|Q)\s*[:.\-\u2013\u2014]?\s*0?{num}\b\s*[:.)\-\u2013\u2014]?",
                rf"(?:^|\n)\s*(?:Answer|Ans|Solution)\s*(?:No\.?|Number|#)?\s*[:.\-\u2013\u2014]?\s*0?{num}\b(?:\s*[:.)\-\u2013\u2014])?",
            ]
            flex_q = self._build_flexible_question_regex(question_text)
            if flex_q:
                heading_patterns.append(flex_q)

            candidate_starts = []
            for pattern in heading_patterns:
                match = re.search(pattern, normalized_text, re.IGNORECASE)
                if match:
                    pos = match.start()
                    # Advance past leading newline if pattern started with \n
                    if normalized_text[pos : pos + 1] == "\n":
                        pos += 1
                    candidate_starts.append(pos)

            if not candidate_starts:
                fuzzy_span = self._find_fuzzy_question_line(normalized_text, question_text)
                if fuzzy_span:
                    candidate_starts.append(fuzzy_span[0])

            positions.append(min(candidate_starts) if candidate_starts else -1)

        # Fallback if NO explicit Question/Task markers matched anywhere in the document
        if all(pos == -1 for pos in positions):
            if len(questions) == 1:
                body = self._strip_header_metadata(normalized_text)
                body = self._clean_extracted_section(body, 1, questions[0].get("question", ""))
                return [body]

            # Multi-question fallback: look for top-level numbered sections ("1.", "2.", ...)
            body = self._strip_header_metadata(normalized_text)
            numbered_positions = []
            last_pos = 0
            for i in range(len(questions)):
                num = i + 1
                m = re.search(
                    rf"(?:^|\n)\s*0?{num}\s*[.):\-]\s+",
                    body[last_pos:],
                )
                if m:
                    found_at = last_pos + m.start()
                    if body[found_at : found_at + 1] == "\n":
                        found_at += 1
                    numbered_positions.append(found_at)
                    last_pos = found_at + 1
                else:
                    numbered_positions.append(-1)

            if sum(1 for p in numbered_positions if p != -1) >= 2:
                fallback_answers = []
                for i, item in enumerate(questions):
                    start = numbered_positions[i]
                    if start == -1:
                        fallback_answers.append("")
                        continue
                    end_candidates = [p for p in numbered_positions[i + 1 :] if p > start]
                    end = min(end_candidates) if end_candidates else len(body)
                    sec = re.sub(rf"^\s*0?{i + 1}\s*[.):\-]\s*", "", body[start:end], count=1)
                    fallback_answers.append(
                        self._clean_extracted_section(sec, i + 1, item.get("question", ""))
                    )
                return fallback_answers

            # Unnumbered multi-question essay fallback: use cleaned body for Q1 or split paragraphs
            return [body] + ["" for _ in range(len(questions) - 1)]

        answers = []
        for i, item in enumerate(questions):
            start = positions[i]
            if start == -1:
                answers.append("")
                continue

            end_positions = [p for p in positions[i + 1 :] if p > start]
            end = min(end_positions) if end_positions else len(normalized_text)
            section = normalized_text[start:end]
            cleaned_section = self._clean_extracted_section(
                section, i + 1, item.get("question", "")
            )
            answers.append(cleaned_section)

        return answers
