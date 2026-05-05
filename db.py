from sqlmodel import SQLModel, Field, create_engine, Session
from typing import Optional
from datetime import datetime

class Resume(SQLModel, table=True):
    __tablename__ = "resumes"
    __table_args__ = {'extend_existing': True}
    
    id: Optional[int] = Field(default=None, primary_key=True)
    file_name: str
    is_embedded: bool = Field(default=False)
    created_at: datetime = Field(default_factory=datetime.utcnow)

class JobDescription(SQLModel, table=True):
    __tablename__ = "job_descriptions"
    __table_args__ = {'extend_existing': True}
    
    id: Optional[int] = Field(default=None, primary_key=True)
    file_name: str
    jd_text: str
    cached_results: Optional[str] = Field(default=None)
    cached_at: Optional[datetime] = Field(default=None)
    created_at: datetime = Field(default_factory=datetime.utcnow)

def get_engine(db_url: str):
    return create_engine(db_url)

def init_db(db_url: str):
    engine = get_engine(db_url)
    SQLModel.metadata.create_all(engine)
    return engine

def get_session(db_url: str) -> Session:
    engine = get_engine(db_url)
    return Session(engine)
