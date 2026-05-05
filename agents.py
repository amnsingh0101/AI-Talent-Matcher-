from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


class CandidateLLMEval(BaseModel):
    db_id: int = Field(
        description="The numeric database ID of the candidate matching exactly what was provided in the chunks metadata."
    )
    filename: str = Field(
        description="The filename of the candidate matching exactly what was provided."
    )
    score: int = Field(
        description="A score from 0 to 100 indicating how well the candidate matches the job description."
    )
    reasoning: str = Field(
        description="A brief explanation for the given score, highlighting key matches or missing skills."
    )


class BatchLLMEvaluation(BaseModel):
    candidates: list[CandidateLLMEval]


class CandidateEvaluation(BaseModel):
    name_of_person: str
    score: int
    reasoning: str


class CandidateResult(BaseModel):
    db_id: int
    filename: str
    evaluation: CandidateEvaluation


def get_llm():
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


system_prompt = """You are an expert technical recruiter analyzing a batch of resumes against a job description.
Your goal is to evaluate multiple candidates and return a structured assessment containing scores and reasoning for EACH candidate provided.

Please structure your assessment around:
1. Hard Skills & Tech Stack Alignment
2. Experience Level & Scope of Responsibilities
3. Measurable Impact & Quantifiable Results
4. Domain Knowledge & Education Requirements

Compute a final score from 0 to 100 based on these dimensions.
Provide a concise but highly critical reasoning that directly references the strengths and gaps found in the resume against the JD. Provide exact structured output for every single candidate listed. Pay careful attention to the candidate's provided DB_ID and FILENAME.
"""

evaluator_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        (
            "user",
            "Job Description:\n{job_description}\n\nCandidate Batch Data:\n{batch_resume_text}",
        ),
    ]
)


def evaluate_candidates_batch(
    job_description: str, batch_resume_text: str
) -> BatchLLMEvaluation:
    llm = get_llm()
    structured_llm = llm.with_structured_output(BatchLLMEvaluation)
    chain = evaluator_prompt | structured_llm

    result = chain.invoke(
        {"job_description": job_description, "batch_resume_text": batch_resume_text}
    )
    return result
