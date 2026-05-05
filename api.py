from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Form,
    Header,
    BackgroundTasks,
)
import time
import os
import tempfile
from typing import List, Optional
from db import init_db, get_session, Resume, JobDescription
from sqlmodel import select
from vector_db import get_vector_store
from graph import build_graph
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="AI Talent Matcher API")

DB_URL = os.getenv(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/postgres"
)


@app.on_event("startup")
def startup_event():
    os.makedirs("resumes", exist_ok=True)

    # Try connecting to Postgres with a retry loop to give Docker time to boot
    max_retries = 5
    for attempt in range(max_retries):
        try:
            init_db(DB_URL)
            print("Successfully initialized PostgreSQL database schemas.")

            # Patch database schema dynamically if missing
            try:
                from sqlalchemy import text

                session = get_session(DB_URL)
                try:
                    session.exec(
                        text(
                            "ALTER TABLE resumes ADD COLUMN is_embedded BOOLEAN DEFAULT FALSE;"
                        )
                    )
                    session.commit()
                except:
                    session.rollback()

                try:
                    session.exec(
                        text(
                            "ALTER TABLE job_descriptions ADD COLUMN cached_results TEXT DEFAULT NULL;"
                        )
                    )
                    session.commit()
                except:
                    session.rollback()

                try:
                    session.exec(
                        text(
                            "ALTER TABLE job_descriptions ADD COLUMN cached_at TIMESTAMP DEFAULT NULL;"
                        )
                    )
                    session.commit()
                except:
                    session.rollback()
            except Exception:
                pass

            break  # Exit the loop if perfectly initialized
        except Exception as e:
            print(f"Database connection attempt {attempt + 1} failed: {e}")
            time.sleep(3)
            if attempt == max_retries - 1:
                print("Warning: Could not handshake with PostgreSQL during startup.")


def process_single_resume(db_id: int, file_path: str, filename: str, openai_key: str):
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key
    session = get_session(DB_URL)
    try:
        resume = session.get(Resume, db_id)
        if resume and not resume.is_embedded:
            vector_store = get_vector_store()
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, chunk_overlap=100
            )
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            chunks = text_splitter.split_documents(docs)
            for chunk in chunks:
                chunk.metadata["filename"] = filename
                chunk.metadata["db_id"] = db_id
            vector_store.add_documents(chunks)
            resume.is_embedded = True
            session.add(resume)
            session.commit()
    except Exception as e:
        print(f"Background Vectorization error for {filename}: {e}")
    finally:
        session.close()


@app.get("/")
async def root():
    return {"status": "healthy"}


@app.get("/api/job_descriptions")
async def get_jds():
    session = get_session(DB_URL)
    try:
        jds = session.exec(
            select(JobDescription).order_by(JobDescription.created_at.desc())
        ).all()
        return {
            "job_descriptions": [
                {"id": jd.id, "file_name": jd.file_name, "created_at": jd.created_at}
                for jd in jds
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@app.post("/api/resumes")
async def upload_resumes(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    x_openai_key: str = Header(None),
    x_langchain_key: str = Header(None),
):
    x_openai_key = x_openai_key or os.getenv("OPENAI_API_KEY")
    if not x_openai_key:
        raise HTTPException(status_code=400, detail="OpenAI API Key is missing.")
    os.environ["OPENAI_API_KEY"] = x_openai_key
    if x_langchain_key:
        os.environ["LANGCHAIN_API_KEY"] = x_langchain_key
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = "ai-talent-matcher"

    session = get_session(DB_URL)
    added_count = 0
    try:
        for uploaded_file in files:
            save_path = os.path.join("resumes", uploaded_file.filename)
            content = await uploaded_file.read()
            with open(save_path, "wb") as f:
                f.write(content)

            new_resume = Resume(file_name=uploaded_file.filename)
            session.add(new_resume)
            session.commit()
            session.refresh(new_resume)

            background_tasks.add_task(
                process_single_resume,
                new_resume.id,
                save_path,
                uploaded_file.filename,
                x_openai_key,
            )

            added_count += 1

        return {"status": "success", "added": added_count}
    except Exception as e:
        session.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@app.post("/api/analyze")
async def analyze_candidates(
    file: Optional[UploadFile] = File(None),
    jd_id: Optional[int] = Form(None),
    x_openai_key: str = Header(None),
    x_langchain_key: str = Header(None),
):
    x_openai_key = x_openai_key or os.getenv("OPENAI_API_KEY")
    if not x_openai_key:
        raise HTTPException(status_code=400, detail="OpenAI API Key is missing.")
    os.environ["OPENAI_API_KEY"] = x_openai_key
    if x_langchain_key or os.getenv("LANGCHAIN_API_KEY"):
        os.environ["LANGCHAIN_API_KEY"] = x_langchain_key or os.getenv(
            "LANGCHAIN_API_KEY"
        )
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = "ai-talent-matcher"

    if not file and not jd_id:
        raise HTTPException(
            status_code=400, detail="Must provide either a file or a jd_id."
        )

    session = get_session(DB_URL)
    try:
        # 1. Sync missing Resumes to Vector DB before analysis
        from sqlmodel import select

        unembedded_resumes = session.exec(
            select(Resume).where(Resume.is_embedded == False)
        ).all()
        if unembedded_resumes:
            vector_store = get_vector_store()
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, chunk_overlap=100
            )

            for r in unembedded_resumes:
                file_path = os.path.join("resumes", r.file_name)
                if os.path.exists(file_path):
                    loader = PyPDFLoader(file_path)
                    docs = loader.load()
                    chunks = text_splitter.split_documents(docs)
                    for chunk in chunks:
                        chunk.metadata["filename"] = r.file_name
                        chunk.metadata["db_id"] = r.id

                    vector_store.add_documents(chunks)
                    r.is_embedded = True
                    session.add(r)
            session.commit()

        if jd_id:
            db_jd = session.get(JobDescription, jd_id)
            if not db_jd:
                raise HTTPException(
                    status_code=404, detail="Job Description not found in DB."
                )

            # Intercept request and respond instantly if cache found!
            if db_jd.cached_results:
                from datetime import datetime, timedelta

                cache_time = db_jd.cached_at or db_jd.created_at
                if (datetime.utcnow() - cache_time) < timedelta(days=30):
                    try:
                        import json

                        cached_data = json.loads(db_jd.cached_results)
                        return {
                            "status": "success",
                            "jd_id": db_jd.id,
                            "jd_filename": db_jd.file_name,
                            "jd_text": db_jd.jd_text,
                            "evaluations": cached_data,
                            "cached": True,
                        }
                    except Exception as e:
                        print(f"Failed to parse cached results, recalculating: {e}")

            jd_text = db_jd.jd_text
            jd_file_name = db_jd.file_name
            actual_jd_id = db_jd.id
        else:
            # Save temp JD
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_jd:
                content = await file.read()
                tmp_jd.write(content)
                tmp_jd_path = tmp_jd.name

            # Load JD text
            import re

            loader = PyPDFLoader(tmp_jd_path)
            docs = loader.load()
            raw_text = "\n".join([doc.page_content for doc in docs])

            # Clean up aggressive newline wrapping from PDF loaders
            jd_text = re.sub(r"(?<!\n)\n(?!\n)", " ", raw_text)
            jd_text = re.sub(r"\n{3,}", "\n\n", jd_text)

            os.unlink(tmp_jd_path)

            # Content-Based Cache Intercept
            # If they upload the exact same text again as a new JD, catch it and return the cache
            from sqlmodel import select
            import json

            existing_jd = session.exec(
                select(JobDescription).where(JobDescription.jd_text == jd_text)
            ).first()
            if existing_jd and existing_jd.cached_results:
                from datetime import datetime, timedelta

                cache_time = existing_jd.cached_at or existing_jd.created_at
                if (datetime.utcnow() - cache_time) < timedelta(days=30):
                    try:
                        return {
                            "status": "success",
                            "jd_id": existing_jd.id,
                            "jd_filename": existing_jd.file_name,
                            "jd_text": existing_jd.jd_text,
                            "evaluations": json.loads(existing_jd.cached_results),
                            "cached": True,
                        }
                    except Exception:
                        pass

            # Save JD to Postgres
            new_jd = JobDescription(file_name=file.filename, jd_text=jd_text)
            session.add(new_jd)
            session.commit()
            session.refresh(new_jd)
            jd_file_name = new_jd.file_name
            actual_jd_id = new_jd.id

            # EARLY RETURN: If a new JD is uploaded, just store it to DB, do NOT generate LLM evaluations!
            return {
                "status": "success",
                "jd_id": actual_jd_id,
                "jd_filename": jd_file_name,
                "jd_text": jd_text,
                "evaluations": [],
                "cached": False,
            }

        # Run graph
        app_graph = build_graph()
        initial_state = {
            "job_description_text": jd_text,
            "db_url": DB_URL,
            "resume_texts": [],
            "evaluations": [],
            "status": "Starting",
        }

        final_state = app_graph.invoke(initial_state)
        evaluations = final_state.get("evaluations", [])

        # Format response into native Python structures
        results = []
        for eval_rec in evaluations:
            results.append(
                {
                    "db_id": eval_rec.db_id,
                    "filename": eval_rec.filename,
                    "name": eval_rec.evaluation.name_of_person,
                    "score": eval_rec.evaluation.score,
                    "reasoning": eval_rec.evaluation.reasoning,
                }
            )

        # Assign JSON Cache payload into the SQL database natively
        import json

        db_jd_to_cache = session.get(JobDescription, actual_jd_id)
        if db_jd_to_cache:
            from datetime import datetime

            db_jd_to_cache.cached_results = json.dumps(results)
            db_jd_to_cache.cached_at = datetime.utcnow()
            session.add(db_jd_to_cache)
            session.commit()

        return {
            "status": "success",
            "jd_id": actual_jd_id,
            "jd_filename": jd_file_name,
            "jd_text": jd_text,
            "evaluations": results,
            "cached": False,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()
