import ast
import re
from typing import Any, Dict, List

from .base_agent import EvaluationAgent
from utils.llm_service import LLMService


class CodeEvaluationAgent(EvaluationAgent):
    """Evaluates student code submissions through static analysis."""

    def __init__(self):
        super().__init__()
        self.llm_service = LLMService()
        self.STOP_WORDS = {
            "function", "return", "class", "solution", "input", "output", "code", 
            "string", "include", "std", "write", "example", "explanation", "leetcode",
            "implement", "given", "problem", "following", "int", "float", "double", 
            "bool", "void", "vector", "list", "map", "set", "array", "if", "for", 
            "while", "const", "main", "args", "public", "private"
        }
    
    def _detect_language(self, code: str, filename: str = "") -> str:
        """Detect programming language from code or filename."""
        if filename:
            ext = filename.lower().split('.')[-1] if '.' in filename else ""
            if ext in ['cpp', 'cc', 'cxx', 'h', 'hpp']:
                return 'cpp'
            elif ext == 'py':
                return 'python'
        
        # Fallback: check code patterns
        if '#include' in code or 'std::' in code:
            return 'cpp'
        return 'python'

    def evaluate(self, input_data: Any) -> Dict[str, Any]:
        """
        Evaluate student code through specific LLM AutoGrader prompts.
        """
        problem_statement = input_data.get("problem_statement", "")
        rubric = input_data.get("rubric", {})
        student_code = input_data.get("student_code", "")
        filename = input_data.get("filename", "")

        feedback = []

        if not self.llm_service.enabled:
            return {
                "score": 0,
                "max_score": 100,
                "feedback": ["LLM is disabled. Cannot run specific prompt evaluations."]
            }

        # Step 1: DriveSubmissionValidator
        validator_output = self.llm_service.validate_submission(filename, student_code)
        
        if validator_output:
            status = validator_output.get("submission_status", "REJECTED")
            reason = validator_output.get("reason", "Unknown reason")
            student_name = validator_output.get("student_name")
            roll_number = validator_output.get("roll_number")
            
            if status == "REJECTED":
                return {
                    "score": 0,
                    "max_score": 100,
                    "feedback": [f"❌ VALIDATION REJECTED: {reason}"]
                }
            
            feedback.append(f"✓ VALIDATION ACCEPTED: {reason}")
            if student_name and roll_number:
                feedback.append(f"Identified Student: {student_name} ({roll_number})")
        
        # Step 2: Grader (Generic based on user rubric)
        criteria = rubric.get("criteria", {})
        if criteria:
            grading_output = self.llm_service.grade_code_generic(student_code, problem_statement, criteria)
            feedback_prefix = "✓ GRADING"
        else:
            # Fallback to the specific stack grader if no criteria provided
            grading_output = self.llm_service.grade_stack_array(student_code)
            feedback_prefix = "✓ STACK_GRADER"
        
        if grading_output:
            score = grading_output.get("marks_obtained", 0)
            max_score = grading_output.get("max_marks", 100)
            verdict = grading_output.get("final_verdict", "UNKNOWN")
            detailed_feedback = grading_output.get("detailed_feedback", "")
            missing_concepts = grading_output.get("missing_concepts", [])
            concepts_detected = grading_output.get("concepts_detected", [])
            
            feedback.append(f"{feedback_prefix}: {verdict}")
            if concepts_detected:
                feedback.append(f"✓ Concepts Found: {', '.join(concepts_detected)}")
            if missing_concepts:
                feedback.append(f"❌ Concepts Missing: {', '.join(missing_concepts)}")
            
            feedback.append(f"Feedback: {detailed_feedback}")
            
            # Step 3: Semantic Evaluator (gemini feedback generation)
            findings = [f for f in feedback if f.startswith("✓") or f.startswith("❌")]
            semantic_feedback = self.llm_service.generate_semantic_feedback(
                context_type="code",
                submission_content=student_code,
                rubric_context=json.dumps(rubric),
                deterministic_findings=findings,
                missing_concepts=missing_concepts,
                relevance_status="RELEVANT" if verdict == "CORRECT" else "PARTIAL",
                evaluation_mode="EVALUATION"
            )
            
            if semantic_feedback:
                feedback.append("--- Detailed LLM Analysis ---")
                feedback.extend(semantic_feedback)
                
            return {
                "score": score,
                "max_score": max_score,
                "feedback": feedback
            }

        return {
            "score": 0,
            "max_score": 100,
            "feedback": ["❌ Evaluation failed to produce JSON output."]
        }

    def _evaluate_approach(
        self, code: str, problem: str, feedback: List[str], language: str = "python"
    ) -> float:
        """Evaluate if the approach addresses the problem."""
        
        # Step 1: LLM-based Relevance Check (Primary Gate)
        llm_verdict = None
        if self.llm_service.enabled:
            llm_verdict = self.llm_service.check_relevance(problem, code, "code")
            self._last_relevance_verdict = llm_verdict
            
            # Handle verdicts strictly
            if llm_verdict == "IRRELEVANT":
                # SILENT RETURN for Hard Gate
                return 0
            elif llm_verdict == "PARTIAL":
                feedback.append("⚠️ LLM found partial relevance. Proceeding with reduced scoring.")
                # Continue to keyword check but cap the score
            elif llm_verdict == "RELEVANT":
                feedback.append("✓ LLM verified submission is relevant to the problem.")
                # Continue to keyword check for final scoring
            elif llm_verdict == "UNCERTAIN":
                # feedback.append("⚠️ LLM could not determine relevance. Falling back to keyword analysis.")
                pass
                # Continue to keyword check as fallback

        score = 0  # Base score removed via previous fix, keeping it 0 here.

        if language == "python":
            return self._evaluate_approach_python(code, problem, feedback, llm_verdict)
        else:  # C++
            return self._evaluate_approach_cpp(code, problem, feedback, llm_verdict)


    
    def _evaluate_approach_python(
        self, code: str, problem: str, feedback: List[str], llm_verdict: str = None
    ) -> float:
        """Evaluate Python code approach using AST."""
        score = 0

        try:
            tree = ast.parse(code)
        except SyntaxError:
            feedback.append("Code has syntax errors. Review and fix them.")
            return 0

        # Simple keyword matching for problem relevance (Fallback/Heuristic)
        problem_keywords = [w for w in set(re.findall(r'\b\w{4,}\b', problem.lower())) if w not in self.STOP_WORDS]
        
        code_lower = code.lower()
        
        covered_keywords = [w for w in problem_keywords if w in code_lower]
        missing_keywords = [w for w in problem_keywords if w not in code_lower]
        
        # Store for LLM use
        self._last_missing_concepts = missing_keywords
        
        keyword_matches = len(covered_keywords)

        # Strict Threshold Calculation
        total_keywords = len(problem_keywords)
        match_ratio = len(covered_keywords) / total_keywords if total_keywords > 0 else 0

        # LLM-based scoring (if LLM gave a verdict)
        if llm_verdict in ["RELEVANT", "PARTIAL"]:
             # LLM confirmed relevance, use keyword match to refine score
             if match_ratio >= 0.3 or len(covered_keywords) >= 3:
                 score = 100 if llm_verdict == "RELEVANT" else 80
                 feedback.append(f"Relevant approach with good keyword alignment.")
             elif match_ratio >= 0.15:
                 score = 90 if llm_verdict == "RELEVANT" else 60
                 feedback.append(f"Relevant approach (LLM verified).")
             else:
                 score = 80 if llm_verdict == "RELEVANT" else 30

                 feedback.append("LLM verified relevance, but keyword match is minimal.")
        
        # Fallback (LLM disabled, uncertain, or failed) - BE STRICT
        else:
            if match_ratio >= 0.25 or len(covered_keywords) >= 2:
                score = 75
                msg = f"Code appears relevant based on keyword match ({len(covered_keywords)} matches)."
                feedback.append(msg)
            else:
                # SILENT RETURN for Hard Gate
                self._last_relevance_verdict = "IRRELEVANT"
                return 0  # Fail-Closed: Irrelevant if not 25%+ match or <3 keywords

        return min(score, 100)

    
    def _evaluate_approach_cpp(
        self, code: str, problem: str, feedback: List[str], llm_verdict: str = None
    ) -> float:
        """Evaluate C++ code approach using regex patterns."""
        score = 0

        # Simple keyword matching for problem relevance (Fallback/Heuristic)
        problem_keywords = [w for w in set(re.findall(r'\b\w{4,}\b', problem.lower())) if w not in self.STOP_WORDS]

        code_lower = code.lower()
        
        covered_keywords = [w for w in problem_keywords if w in code_lower]
        missing_keywords = [w for w in problem_keywords if w not in code_lower]
        
        # Store for LLM use
        self._last_missing_concepts = missing_keywords
        
        keyword_matches = len(covered_keywords)

        # Strict Threshold Calculation
        total_keywords = len(problem_keywords)
        match_ratio = len(covered_keywords) / total_keywords if total_keywords > 0 else 0

        # LLM-based scoring (if LLM gave a verdict)
        if llm_verdict in ["RELEVANT", "PARTIAL"]:
             # LLM confirmed relevance, use keyword match to refine score
             if match_ratio >= 0.3 or len(covered_keywords) >= 3:
                 score = 100 if llm_verdict == "RELEVANT" else 80
                 feedback.append(f"Relevant approach with good keyword alignment.")
             elif match_ratio >= 0.15:
                 score = 90 if llm_verdict == "RELEVANT" else 60
                 feedback.append(f"Relevant approach (LLM verified).")
             else:
                 score = 80 if llm_verdict == "RELEVANT" else 30
                 feedback.append("LLM verified relevance, but keyword match is minimal.")
        else:
            # Fallback (LLM disabled, uncertain, or failed) - Strict
            if match_ratio >= 0.25 or len(covered_keywords) >= 2:
                score = 75
                msg = f"Code appears relevant based on keyword match ({len(covered_keywords)} matches)."
                feedback.append(msg)
            else:
                # SILENT RETURN for Hard Gate
                self._last_relevance_verdict = "IRRELEVANT"
                return 0  # Irrelevant submission

        return min(score, 100)


    def _evaluate_readability(self, code: str, feedback: List[str], language: str = "python") -> float:
        """Evaluate code readability."""
        score = 0

        lines = code.split("\n")
        long_lines = sum(1 for line in lines if len(line.strip()) > 100)

        if long_lines == 0:
            score += 60
            feedback.append("Line length is appropriate for readability.")
        else:
            feedback.append(
                f"→ {long_lines} lines exceed 100 characters. Break them into shorter lines."
            )

        # Check for comments (language-specific)
        if language == "python":
            comment_lines = sum(1 for line in lines if line.strip().startswith("#"))
        else:  # C++
            # Count both // and /* */ style comments
            single_line_comments = sum(1 for line in lines if "//" in line)
            multi_line_comments = len(re.findall(r'/\*.*?\*/', code, re.DOTALL))
            comment_lines = single_line_comments + multi_line_comments
        
        if comment_lines > 0:
            score += 40
            feedback.append(f"Code includes comments ({comment_lines} found).")
        else:
            feedback.append("→ Add comments to explain your logic.")

        return min(score, 100)

    def _evaluate_structure(self, code: str, feedback: List[str], language: str = "python") -> float:
        """Evaluate code structure and organization."""
        score = 0

        if language == "python":
            try:
                tree = ast.parse(code)
            except SyntaxError:
                return 0

            # Count functions and classes
            functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
            classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]

            total_definitions = len(functions) + len(classes)

            if total_definitions > 0:
                score += 60
                feedback.append(f"Good modularization ({total_definitions} functions/classes).")
            else:
                feedback.append("→ Consider breaking code into functions for reusability.")

            # Check for meaningful variable names (simple heuristic)
            assignments = [
                n for n in ast.walk(tree)
                if isinstance(n, ast.Assign)
            ]
            if assignments:
                score += 40
                feedback.append("Code uses variable assignments (structured logic).")
        else:  # C++
            # Count functions and classes using regex
            function_pattern = r'\w+\s+\w+\s*\([^)]*\)\s*\{'
            functions = re.findall(function_pattern, code)
            
            class_pattern = r'class\s+\w+'
            classes = re.findall(class_pattern, code)
            
            total_definitions = len(functions) + len(classes)
            
            if total_definitions > 0:
                score += 60
                feedback.append(f"Good modularization ({total_definitions} functions/classes).")
            else:
                feedback.append("→ Consider breaking code into functions for reusability.")
            
            # Check for namespace or header guards
            if 'namespace' in code or 'std::' in code or ('#ifndef' in code and '#define' in code):
                score += 40
                feedback.append("✓ Code uses namespaces/guards (good C++ practice).")

        return min(score, 100)

    def _evaluate_effort(self, code: str, feedback: List[str], language: str = "python") -> float:
        """Evaluate visible effort and complexity."""
        score = 0

        lines = code.split("\n")
        # Filter out comments based on language
        if language == "python":
            non_empty_lines = [l for l in lines if l.strip() and not l.strip().startswith("#")]
        else:  # C++
            non_empty_lines = [l for l in lines if l.strip() and not l.strip().startswith("//")]
        
        code_lines = len(non_empty_lines)

        if code_lines > 5:
            score += 60
            feedback.append("Substantial code submission" + f" ({code_lines} lines).")
        elif code_lines > 0:
            score += 30
            feedback.append("→ Your solution is brief. Consider adding more logic or cases.")

        # Count control flow statements
        if language == "python":
            try:
                tree = ast.parse(code)
                control_flow = sum(
                    1 for n in ast.walk(tree)
                    if isinstance(n, (ast.If, ast.For, ast.While))
                )
                if control_flow > 0:
                    score += 40
                    feedback.append(
                        f"✓ Code includes control flow ({control_flow} conditions/loops)."
                    )
            except SyntaxError:
                pass
        else:  # C++
            # Count if, for, while, switch statements
            control_patterns = [
                r'\bif\s*\(',
                r'\bfor\s*\(',
                r'\bwhile\s*\(',
                r'\bswitch\s*\('
            ]
            control_flow = sum(len(re.findall(pattern, code)) for pattern in control_patterns)
            if control_flow > 0:
                score += 20
                feedback.append(
                    f"✓ Code includes control flow ({control_flow} conditions/loops)."
                )

        return min(score, 100)
