import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Configure Page
st.set_page_config(
    page_title="AI Talent Matcher",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Premium Look
st.markdown(
    """
<style>
    :root {
        --primary-color: #4CAF50;
        --secondary-color: #f4f4f9;
        --text-color: #333333;
        --card-bg: #ffffff;
    }
    
    h1 {
        font-family: 'Inter', sans-serif;
        color: #1a202c;
        font-weight: 800;
        text-align: center;
        padding-bottom: 2rem;
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        width: 100%;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    
    .candidate-card {
        background-color: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        border-left: 5px solid #4b6cb7;
        transition: transform 0.2s;
    }
    
    .candidate-card:hover {
        transform: translateX(5px);
    }
    
    .candidate-score {
        font-size: 2rem;
        font-weight: bold;
        color: #4b6cb7;
    }
    
    .candidate-name {
        font-size: 1.25rem;
        font-weight: 600;
        color: #2d3748;
        margin-bottom: 0.2rem;
    }
    .candidate-meta {
        font-size: 0.9rem;
        color: #718096;
        margin-bottom: 0.5rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.title("AI Talent Matcher")

# API Setup
api_url = os.environ.get("API_URL", "http://localhost:8000")
if os.environ.get("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = "ai-talent-matcher"
# Check API health implicitly
try:
    requests.get(api_url)
    api_connected = True
except:
    api_connected = False
    st.error(
        "Failed to connect to backend API server. Ensure `uvicorn api:app` is running."
    )

if api_connected:
    tab1, tab2 = st.tabs(["Database Management", "Candidate Analysis"])

    with tab1:
        st.markdown("### Upload Resumes to Database")
        uploaded_resumes = st.file_uploader(
            "Upload Resumes (PDFs)", type=["pdf"], accept_multiple_files=True
        )
        if st.button("Store in Database"):
            if uploaded_resumes:
                with st.spinner("Uploading and storing resumes via API..."):
                    files_payload = [
                        ("files", (file.name, file.getvalue(), "application/pdf"))
                        for file in uploaded_resumes
                    ]
                    headers = {
                        "x-openai-key": os.getenv("OPENAI_API_KEY", ""),
                        "x-langchain-key": os.getenv("LANGCHAIN_API_KEY", ""),
                    }
                    try:
                        response = requests.post(
                            f"{api_url}/api/resumes",
                            files=files_payload,
                            headers=headers,
                        )
                        if response.status_code == 200:
                            data = response.json()
                            st.success(
                                f"Successfully stored {data.get('added', 0)} resume(s) via API and embedded into Qdrant!"
                            )
                        else:
                            st.error(f"API Error: {response.text}")
                    except Exception as e:
                        st.error(f"Failed to connect: {e}")
            else:
                st.warning("Please select at least one PDF.")

    with tab2:
        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown("### Job Description")

            jd_col1, jd_col2 = st.columns(2)

            selected_jd_id = None
            jd_file = None
            analyze_existing_btn = False
            upload_new_btn = False

            with jd_col1:
                st.markdown("#### Existing JD")
                try:
                    jd_resp = requests.get(f"{api_url}/api/job_descriptions")
                    if jd_resp.status_code == 200:
                        jds = jd_resp.json().get("job_descriptions", [])
                        if jds:
                            options = {
                                f"{jd['id']} - {jd['file_name']} ({jd['created_at'][:10]})": jd[
                                    "id"
                                ]
                                for jd in jds
                            }
                            selected_label = st.selectbox(
                                "Select Historical JD:", list(options.keys())
                            )
                            selected_jd_id = options[selected_label]
                            analyze_existing_btn = st.button(
                                "Analyze Candidates", key="btn_exist"
                            )
                        else:
                            st.info("No historical JDs found. Please upload one.")
                except:
                    st.error("Failed to fetch historical JDs.")

            with jd_col2:
                st.markdown("#### Upload New JD")
                jd_file = st.file_uploader("Upload JD (PDF format)", type=["pdf"])
                upload_new_btn = st.button("Upload Job Description", key="btn_new")

        with col2:
            analyze_btn = analyze_existing_btn or upload_new_btn

            if analyze_btn:
                jd_mode = (
                    "Select Existing JD" if analyze_existing_btn else "Upload New JD"
                )
                if not os.getenv("OPENAI_API_KEY"):
                    st.error(
                        "Please verify that OPENAI_API_KEY is configured in your .env file."
                    )
                elif jd_mode == "Upload New JD" and not jd_file:
                    st.error("Please upload a Job Description PDF.")
                elif jd_mode == "Select Existing JD" and not selected_jd_id:
                    st.error("Please select an existing Job Description.")
                else:
                    with st.spinner(
                        "Sending JD to API and fetching analyzed candidates..."
                    ):
                        try:
                            headers = {
                                "x-openai-key": os.getenv("OPENAI_API_KEY", ""),
                                "x-langchain-key": os.getenv("LANGCHAIN_API_KEY", ""),
                            }
                            if jd_mode == "Upload New JD":
                                files = {
                                    "file": (
                                        jd_file.name,
                                        jd_file.getvalue(),
                                        "application/pdf",
                                    )
                                }
                                response = requests.post(
                                    f"{api_url}/api/analyze",
                                    files=files,
                                    headers=headers,
                                )
                            else:
                                data_payload = {"jd_id": selected_jd_id}
                                response = requests.post(
                                    f"{api_url}/api/analyze",
                                    data=data_payload,
                                    headers=headers,
                                )

                            if response.status_code == 200:
                                data = response.json()
                                evaluations = data.get("evaluations", [])
                                jd_text = data.get("jd_text", "")

                                st.success(
                                    f"Analysis complete! Evaluated top candidates."
                                )

                                if data.get("cached", False):
                                    st.info(
                                        "Results instantly loaded from historical database cache."
                                    )

                                # Show JD details using expender or markdown
                                with st.expander(
                                    "View Tracked Job Description", expanded=True
                                ):
                                    st.markdown(
                                        f"**Database Tracking ID:** {data.get('jd_id')} | **Filename:** {data.get('jd_filename')}"
                                    )
                                    st.write(
                                        jd_text[:1000]
                                        + ("..." if len(jd_text) > 1000 else "")
                                    )

                                if jd_mode == "Upload New JD":
                                    st.success(
                                        "JD successfully stored! Please select it from 'Existing JDs' to evaluate and view the Top Candidates."
                                    )
                                else:
                                    st.markdown("### Top Candidates")
                                    if not evaluations:
                                        st.warning("No evaluations returned.")
                                    else:
                                        for rank, eval_rec in enumerate(evaluations, 1):
                                            st.markdown(
                                                f"""
                                            <div class="candidate-card">
                                                <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                                                    <div>
                                                        <div class="candidate-name">#{rank} {eval_rec["name"]}</div>
                                                        <div class="candidate-meta">DB ID: {eval_rec["db_id"]} | File: {eval_rec["filename"]}</div>
                                                    </div>
                                                    <div class="candidate-score">{eval_rec["score"]}/100</div>
                                                </div>
                                                <p style="color: #4a5568; margin-top: 10px;"><b>Reasoning:</b> {eval_rec["reasoning"]}</p>
                                            </div>
                                            """,
                                                unsafe_allow_html=True,
                                            )
                            else:
                                st.error(
                                    f"API Error ({response.status_code}): {response.text}"
                                )

                        except Exception as e:
                            st.error(f"An error occurred connecting to API: {str(e)}")
