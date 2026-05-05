from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, START, END
from agents import evaluate_candidates_batch, CandidateResult, CandidateEvaluation
from vector_db import get_vector_store


class GraphState(TypedDict):
    job_description_text: str
    db_url: str
    resume_texts: List[Dict[str, Any]]
    evaluations: List[CandidateResult]
    status: str


def load_resumes_node(state: GraphState):
    """Retrieves top matching resume chunks from Qdrant Vector Store."""
    job_desc = state["job_description_text"]
    resume_texts = []

    try:
        vector_store = get_vector_store()

        # 1. Retrieve top 8 most relevant chunks using Job Description
        top_chunks = vector_store.similarity_search(job_desc, k=8)

        # 2. Group chunks by filename for the Evaluator Agent
        candidate_data = {}
        for chunk in top_chunks:
            filename = chunk.metadata.get("filename")
            db_id = chunk.metadata.get("db_id", 0)
            text = chunk.page_content

            if filename not in candidate_data:
                candidate_data[filename] = {"db_id": db_id, "chunks": []}

            candidate_data[filename]["chunks"].append(text)

        for filename, data in candidate_data.items():
            aggregated_text = "\n...\n".join(data["chunks"])
            resume_texts.append(
                {"db_id": data["db_id"], "filename": filename, "text": aggregated_text}
            )

    except Exception as e:
        print(f"Error querying from Vector DB: {e}")

    return {
        "resume_texts": resume_texts,
        "status": f"Retrieved top chunks for {len(resume_texts)} candidates.",
    }


def evaluate_node(state: GraphState):
    """Evaluates each resume against the job description."""
    job_desc = state["job_description_text"]
    resume_texts = state.get("resume_texts", [])
    evaluations = []

    if not resume_texts:
        return {"evaluations": [], "status": "No candidates to evaluate."}

    # Aggregate all candidates into a single chunk string
    batch_text_blocks = []
    for rt in resume_texts:
        batch_text_blocks.append(
            f"CANDIDATE DB_ID: {rt['db_id']} | FILENAME: {rt['filename']}\n---\nCHUNKS:\n{rt['text']}\n==="
        )

    batch_resume_text = "\n\n".join(batch_text_blocks)

    try:
        # SINGLE LLM CALL
        batch_eval_result = evaluate_candidates_batch(job_desc, batch_resume_text)

        # Map the results back by iterating over the returned candidates list
        for cand_eval in batch_eval_result.candidates:
            eval_result = CandidateEvaluation(
                name_of_person=cand_eval.filename,
                score=cand_eval.score,
                reasoning=cand_eval.reasoning,
            )
            cand_result = CandidateResult(
                db_id=cand_eval.db_id,
                filename=cand_eval.filename,
                evaluation=eval_result,
            )
            evaluations.append(cand_result)

    except Exception as e:
        print(f"Batched Evaluation failed: {e}")

    # Sort evaluations by score descending
    evaluations.sort(key=lambda x: x.evaluation.score, reverse=True)

    return {"evaluations": evaluations, "status": "Evaluation complete."}


def build_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("load_resumes", load_resumes_node)
    workflow.add_node("evaluate", evaluate_node)

    workflow.add_edge(START, "load_resumes")
    workflow.add_edge("load_resumes", "evaluate")
    workflow.add_edge("evaluate", END)

    app = workflow.compile()
    return app
