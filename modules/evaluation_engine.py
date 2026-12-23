import re
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class EvaluationEngine:
    """Multi-signal NLP & semantic closeness engine for evaluating student answers against a teacher's reference answer."""

    STOPWORDS = {
        "the", "is", "are", "was", "were", "be", "been", "being", "a", "an",
        "and", "or", "but", "if", "of", "to", "in", "for", "with", "on", "at",
        "by", "from", "up", "about", "into", "over", "after", "that", "this",
        "these", "those", "it", "its", "as", "can", "could", "may", "might",
        "will", "would", "shall", "should", "must", "do", "does", "did", "done",
        "have", "has", "had", "having", "they", "them", "their", "we", "our",
        "you", "your", "he", "she", "his", "her", "who", "whom", "which", "what",
        "where", "when", "why", "how", "all", "any", "both", "each", "more",
        "most", "other", "some", "such", "no", "nor", "not", "only", "own",
        "same", "so", "than", "too", "very", "also", "just", "there", "here",
        "while", "across", "toward", "towards", "means", "mean", "include",
        "includes", "including", "among", "between", "within", "without",
        "through", "during", "before", "under", "above", "around", "every",
        "many", "much", "make", "makes", "made", "take", "takes", "give",
        "gives", "well", "like", "etc", "thus", "therefore", "however",
    }

    CONCEPT_EQUIVALENTS = {
        "nation": "country",
        "national": "country",
        "state": "country",
        "lawful": "law",
        "legal": "law",
        "regulation": "rule",
        "civic": "citizen",
        "tolerant": "toler",
        "tolerance": "toler",
        "tolerate": "toler",
        "diverse": "divers",
        "diversity": "divers",
        "democratic": "democrac",
        "democracy": "democrac",
        "citizenship": "citizen",
        "responsibilities": "respons",
        "responsibility": "respons",
        "responsible": "respons",
        "responsibly": "respons",
    }

    SUFFIX_RULES = [
        ("ational", "ate"),
        ("tional", "tion"),
        ("enci", "ence"),
        ("anci", "ance"),
        ("izer", "ize"),
        ("ising", "ise"),
        ("izing", "ize"),
        ("isation", "ise"),
        ("ization", "ize"),
        ("ation", ""),
        ("ition", ""),
        ("ator", "ate"),
        ("alism", "al"),
        ("iveness", "ive"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("ibility", "ible"),
        ("ability", "able"),
        ("ment", ""),
        ("ness", ""),
        ("ingly", ""),
        ("edly", ""),
        ("ing", ""),
        ("ed", ""),
        ("ies", "y"),
        ("ful", ""),
        ("less", ""),
        ("ous", ""),
        ("ive", ""),
        ("ly", ""),
        ("es", ""),
        ("s", ""),
    ]

    def clean_text(self, text):
        if not text:
            return ""
        text = text.lower()
        text = re.sub(r"[^a-z0-9_+#\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def stem_word(self, word):
        if word in self.CONCEPT_EQUIVALENTS:
            return self.CONCEPT_EQUIVALENTS[word]
        if len(word) <= 3:
            return word
        for suffix, replacement in self.SUFFIX_RULES:
            if word.endswith(suffix):
                candidate = word[: -len(suffix)] + replacement
                if len(candidate) >= 3:
                    return self.CONCEPT_EQUIVALENTS.get(candidate, candidate)
        return word

    def tokenize_content(self, text):
        cleaned = self.clean_text(text)
        raw_tokens = cleaned.split()
        content_tokens = []
        stemmed_tokens = []
        stem_to_surface = {}

        for tok in raw_tokens:
            if tok in self.STOPWORDS or len(tok) <= 1:
                continue
            stem = self.stem_word(tok)
            content_tokens.append(tok)
            stemmed_tokens.append(stem)
            if stem not in stem_to_surface:
                stem_to_surface[stem] = tok

        return content_tokens, stemmed_tokens, stem_to_surface

    def _split_sentences(self, text):
        if not text:
            return []
        raw_chunks = re.split(r"(?:[.!?\n;]+|\b\d+\.\s+)", text)
        sentences = []
        for chunk in raw_chunks:
            cleaned = self.clean_text(chunk)
            if len(cleaned.split()) >= 3:
                sentences.append(cleaned)
        if not sentences:
            cleaned_all = self.clean_text(text)
            if cleaned_all:
                sentences.append(cleaned_all)
        return sentences

    def _stemmed_text(self, text):
        _, stems, _ = self.tokenize_content(text)
        return " ".join(stems)

    def compute_features(self, student_answer, reference_answer, question=""):
        stu_clean = self.clean_text(student_answer)
        ref_clean = self.clean_text(reference_answer)

        if not stu_clean or not ref_clean:
            return {
                "exact_match": False,
                "concept_coverage": 0.0,
                "phrase_coverage": 0.0,
                "sentence_alignment": 0.0,
                "global_stem_similarity": 0.0,
                "char_similarity": 0.0,
                "completeness": 0.0,
                "matched_concepts": [],
                "missing_concepts": [],
            }

        if stu_clean == ref_clean:
            _, ref_stems, stem_map = self.tokenize_content(reference_answer)
            top_concepts = [stem_map[s] for s in dict.fromkeys(ref_stems)][:8]
            return {
                "exact_match": True,
                "concept_coverage": 1.0,
                "phrase_coverage": 1.0,
                "sentence_alignment": 1.0,
                "global_stem_similarity": 1.0,
                "char_similarity": 1.0,
                "completeness": 1.0,
                "matched_concepts": top_concepts,
                "missing_concepts": [],
            }

        stu_words, stu_stems, _ = self.tokenize_content(student_answer)
        ref_words, ref_stems, ref_stem_surface = self.tokenize_content(reference_answer)
        _, q_stems, _ = self.tokenize_content(question or "")

        if not stu_stems or not ref_stems:
            return {
                "exact_match": False,
                "concept_coverage": 0.0,
                "phrase_coverage": 0.0,
                "sentence_alignment": 0.0,
                "global_stem_similarity": 0.0,
                "char_similarity": 0.0,
                "completeness": 0.0,
                "matched_concepts": [],
                "missing_concepts": [],
            }

        stu_stem_set = set(stu_stems)
        stu_word_set = set(stu_words)
        q_stem_set = set(q_stems)
        unique_ref_stems = list(dict.fromkeys(ref_stems))

        # 1. Weighted Concept Coverage
        total_weight = 0.0
        matched_weight = 0.0
        matched_concepts = []
        missing_concepts = []

        for stem in unique_ref_stems:
            surface = ref_stem_surface.get(stem, stem)
            base_weight = 1.6 if stem not in q_stem_set else 0.75
            if len(surface) >= 6:
                base_weight *= 1.15
            total_weight += base_weight

            is_matched = stem in stu_stem_set or surface in stu_word_set
            if not is_matched and len(surface) >= 5:
                for sw in stu_word_set:
                    if abs(len(sw) - len(surface)) <= 2 and sw[0] == surface[0]:
                        if SequenceMatcher(None, sw, surface).ratio() >= 0.85:
                            is_matched = True
                            break

            if is_matched:
                matched_weight += base_weight
                matched_concepts.append(surface)
            else:
                missing_concepts.append(surface)

        concept_coverage = matched_weight / total_weight if total_weight > 0 else 0.0

        # 2. Windowed Key-Phrase / Co-occurrence Recall
        ref_pairs = []
        for idx in range(len(ref_stems) - 1):
            a, b = ref_stems[idx], ref_stems[idx + 1]
            if a != b:
                ref_pairs.append((a, b))
        unique_pairs = list(dict.fromkeys(ref_pairs))

        if unique_pairs:
            stu_window_pairs = set()
            window_size = 6
            for idx, token_a in enumerate(stu_stems):
                upper = min(len(stu_stems), idx + window_size)
                for j in range(idx + 1, upper):
                    stu_window_pairs.add((token_a, stu_stems[j]))
                    stu_window_pairs.add((stu_stems[j], token_a))
            matched_pairs = sum(1 for pair in unique_pairs if pair in stu_window_pairs)
            phrase_coverage = matched_pairs / len(unique_pairs)
        else:
            phrase_coverage = concept_coverage

        # 3. Global Stemmed Sublinear TF-IDF Similarity (unigrams avoid penalizing natural student paraphrasing)
        stu_stem_doc = " ".join(stu_stems)
        ref_stem_doc = " ".join(ref_stems)
        try:
            stem_vec = TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True)
            stem_mat = stem_vec.fit_transform([stu_stem_doc, ref_stem_doc])
            global_stem_similarity = float(cosine_similarity(stem_mat[0:1], stem_mat[1:2])[0][0])
        except ValueError:
            global_stem_similarity = 0.0

        # 4. Sentence-to-Sentence / Rubric-Point Best-Match Alignment
        ref_sents = [self._stemmed_text(s) for s in self._split_sentences(reference_answer)]
        ref_sents = [s for s in ref_sents if s]
        raw_stu_sents = self._split_sentences(student_answer)
        stu_chunks = [self._stemmed_text(s) for s in raw_stu_sents]
        for idx in range(len(raw_stu_sents) - 1):
            combined = self._stemmed_text(raw_stu_sents[idx] + " " + raw_stu_sents[idx + 1])
            if combined:
                stu_chunks.append(combined)
        for idx in range(len(raw_stu_sents) - 2):
            combined3 = self._stemmed_text(
                raw_stu_sents[idx] + " " + raw_stu_sents[idx + 1] + " " + raw_stu_sents[idx + 2]
            )
            if combined3:
                stu_chunks.append(combined3)
        stu_chunks = [c for c in stu_chunks if c]

        if ref_sents and stu_chunks:
            try:
                chunk_vec = TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True)
                all_mat = chunk_vec.fit_transform(ref_sents + stu_chunks)
                ref_mat = all_mat[: len(ref_sents)]
                stu_mat = all_mat[len(ref_sents) :]
                sim_grid = cosine_similarity(ref_mat, stu_mat)
                best_per_ref = sim_grid.max(axis=1)
                weights = [max(1, len(s.split())) for s in ref_sents]
                sentence_alignment = float(
                    sum(score * w for score, w in zip(best_per_ref, weights)) / sum(weights)
                )
            except ValueError:
                sentence_alignment = global_stem_similarity
        else:
            sentence_alignment = global_stem_similarity

        # 5. Character N-Gram Similarity
        try:
            char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            char_mat = char_vec.fit_transform([stu_clean, ref_clean])
            char_similarity = float(cosine_similarity(char_mat[0:1], char_mat[1:2])[0][0])
        except ValueError:
            char_similarity = 0.0

        # 6. Depth & Completeness Factor
        target_depth = min(max(4, int(len(ref_stems) * 0.55)), 45)
        if len(stu_stems) >= target_depth:
            completeness = 1.0
        else:
            completeness = min(1.0, (len(stu_stems) / max(1, target_depth)) ** 0.65)

        return {
            "exact_match": False,
            "concept_coverage": round(concept_coverage, 4),
            "phrase_coverage": round(phrase_coverage, 4),
            "sentence_alignment": round(sentence_alignment, 4),
            "global_stem_similarity": round(global_stem_similarity, 4),
            "char_similarity": round(char_similarity, 4),
            "completeness": round(completeness, 4),
            "matched_concepts": matched_concepts[:10],
            "missing_concepts": missing_concepts[:8],
        }

    def evaluate_answer(self, student_answer, reference_answer, max_marks, question=""):
        features = self.compute_features(student_answer, reference_answer, question=question)

        if features["exact_match"]:
            return {
                "similarity": 100.0,
                "marks": round(float(max_marks), 2),
                "features": features,
            }

        concept_cov = features["concept_coverage"]
        phrase_cov = features["phrase_coverage"]
        sent_align = features["sentence_alignment"]
        global_sim = features["global_stem_similarity"]
        char_sim = features["char_similarity"]
        completeness = features["completeness"]

        # Relevance Gate: reject completely off-topic submissions cleanly to 0.0
        if (concept_cov < 0.12 and phrase_cov < 0.04 and global_sim < 0.10) or (
            concept_cov < 0.07 and global_sim < 0.07
        ):
            return {
                "similarity": 0.0,
                "marks": 0.0,
                "features": features,
            }

        norm_sent = min(1.0, sent_align / 0.48)
        norm_global = min(1.0, global_sim / 0.42)
        norm_phrase = min(1.0, phrase_cov / 0.58)
        gated_char = char_sim * min(1.0, (concept_cov + global_sim) / 0.28)

        raw_closeness = (
            0.38 * concept_cov
            + 0.24 * norm_sent
            + 0.16 * norm_global
            + 0.13 * norm_phrase
            + 0.09 * gated_char
        ) * completeness

        similarity = round(min(max(raw_closeness * 100.0, 0.0), 100.0), 2)
        marks = round((similarity / 100.0) * float(max_marks), 2)

        return {
            "similarity": similarity,
            "marks": marks,
            "features": features,
        }
