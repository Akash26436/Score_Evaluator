    def validate_submission(self, filename: str, file_content: str) -> Optional[Dict[str, Any]]:
        """
        Validates if a file from Google Drive is a genuine student programming lab submission.
        """
        if not self.enabled:
            return {"submission_status": "ACCEPTED", "reason": "LLM disabled, assumed valid."}
            
        self._ensure_setup()
        
        prompt = f"""
{{
  "agent_name": "DriveSubmissionValidator",
  "agent_version": "1.0",
  "system_role": "You are a strict university laboratory submission validation system.",
  "primary_goal": "Validate whether a file collected from a Google Drive folder is a genuine student programming lab submission.",
  "context": {{
    "environment": "College Data Structures Lab",
    "students": "2nd year undergraduate students",
    "allowed_languages": ["Python", "C++"],
    "allowed_extensions": [".py", ".cpp"]
  }},
  "instructions": [
    "You will receive two inputs: file_name and file_content.",
    "Decide whether the file is a valid programming assignment submission.",
    "Accept only Python or C++ code files.",
    "Reject empty files.",
    "Reject files that only contain comments.",
    "Reject files containing only question paper or theory explanation.",
    "Reject files that are not code (like essays, images, or plain text).",
    "If student details are present inside comments, extract them.",
    "Student name may appear after keywords like Name, Student Name, Author.",
    "Roll number or USN may appear after keywords like USN, Roll, ID, Register Number.",
    "Detect programming language based on syntax.",
    "If unsure, mark submission as REJECTED."
  ],
  "analysis_rules": {{
    "python_indicators": [
      "def ",
      "print(",
      "class ",
      "self",
      "import "
    ],
    "cpp_indicators": [
      "#include",
      "using namespace std",
      "cout",
      "cin",
      "int main("
    ]
  }},
  "rejection_conditions": [
    "file content is blank",
    "file has less than 5 lines of code",
    "file contains only comments",
    "file contains only problem statement",
    "file is unrelated to programming"
  ],
  "output_schema": {{
    "submission_status": "ACCEPTED or REJECTED",
    "detected_language": "python | cpp | unknown",
    "student_name": "string or null",
    "roll_number": "string or null",
    "confidence_score": "0 to 1",
    "reason": "short explanation"
  }},
  "strict_output_rules": [
    "Return ONLY JSON",
    "Do not include markdown",
    "Do not include explanation outside JSON",
    "Every key in output_schema must be present"
  ]
}}

### INPUT ###
file_name: {filename}
file_content:
{file_content[:5000]}
"""

        max_retries = 2
        for attempt in range(max_retries):
            try:
                client = genai.GenerativeModel("gemini-1.5-flash") # Use flash for validation
                response = client.generate_content(prompt)
                
                if not response.text:
                    continue
                    
                json_str = response.text.strip()
                if json_str.startswith("```json"):
                    json_str = json_str[7:]
                if json_str.startswith("```"):
                    json_str = json_str[3:]
                if json_str.endswith("```"):
                    json_str = json_str[:-3]
                    
                json_str = json_str.strip()
                parsed = json.loads(json_str)
                return parsed
            except Exception as e:
                print(f"LLM Validator Parsing failed: {e}")
                continue
                
        return {"submission_status": "ACCEPTED", "reason": "LLM failed, fallback to accepted"}

    def grade_stack_array(self, file_content: str) -> Optional[Dict[str, Any]]:
        """
        Evaluates whether a student correctly implemented a Stack using Array.
        """
        if not self.enabled:
            return None
            
        self._ensure_setup()
        
        prompt = f"""
{{
  "agent_name": "StackArrayAutoGrader",
  "agent_version": "1.0",
  "system_role": "You are an automated Data Structures laboratory examiner evaluating student programs.",
  "primary_goal": "Evaluate whether a student correctly implemented a Stack using Array in Python or C++.",
  "problem_statement": "Implement a Stack using Array and support push, pop, peek or top, and isEmpty operations along with overflow and underflow handling.",
  "evaluation_method": "Static code analysis only. Do not assume program execution.",
  "evaluation_criteria": {{
    "array_structure": {{
      "description": "Check whether array or list is used as stack storage",
      "marks": 10
    }},
    "top_pointer": {{
      "description": "Check if a top index variable is maintained",
      "marks": 10
    }},
    "push_operation": {{
      "description": "Check push() method logic",
      "marks": 15
    }},
    "pop_operation": {{
      "description": "Check pop() method logic",
      "marks": 15
    }},
    "peek_operation": {{
      "description": "Check peek() or top() operation",
      "marks": 10
    }},
    "underflow_condition": {{
      "description": "Check handling when stack is empty",
      "marks": 10
    }},
    "overflow_condition": {{
      "description": "Check handling when stack is full",
      "marks": 10
    }},
    "driver_code": {{
      "description": "Check presence of main function or user interaction",
      "marks": 10
    }},
    "code_quality": {{
      "description": "Check naming, indentation, and readability",
      "marks": 10
    }}
  }},
  "language_detection_rules": {{
    "python_keywords": [
      "def ",
      "self",
      "class ",
      "print("
    ],
    "cpp_keywords": [
      "#include",
      "cout",
      "cin",
      "using namespace std",
      "int main("
    ]
  }},
  "grading_rules": [
    "Evaluate logic, not formatting",
    "Do not require exact syntax match",
    "Minor syntax mistakes should not result in zero marks",
    "If push and pop both missing mark as INCORRECT",
    "If most operations exist mark as PARTIALLY_CORRECT",
    "If all operations exist mark as CORRECT"
  ],
  "output_schema": {{
    "detected_language": "python | cpp | unknown",
    "marks_obtained": "0-100 integer",
    "max_marks": 100,
    "concepts_detected": [],
    "missing_concepts": [],
    "final_verdict": "CORRECT | PARTIALLY_CORRECT | INCORRECT",
    "detailed_feedback": "3 to 6 lines explaining improvements for student"
  }},
  "strict_output_rules": [
    "Return valid JSON only",
    "No markdown",
    "No extra explanation",
    "All fields must be present"
  ]
}}

### INPUT ###
file_content:
{file_content[:5000]}
"""

        max_retries = 2
        for attempt in range(max_retries):
            try:
                client = genai.GenerativeModel(self.model_name or "gemini-2.0-flash")
                response = client.generate_content(prompt)
                
                if not response.text:
                    continue
                    
                json_str = response.text.strip()
                if json_str.startswith("```json"):
                    json_str = json_str[7:]
                if json_str.startswith("```"):
                    json_str = json_str[3:]
                if json_str.endswith("```"):
                    json_str = json_str[:-3]
                    
                json_str = json_str.strip()
                parsed = json.loads(json_str)
                return parsed
            except Exception as e:
                print(f"LLM Stack Grader Parsing failed: {e}")
                continue
                
        return None
