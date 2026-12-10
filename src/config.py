from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # LLM provider selection: "gemini" (cloud API) or "ollama" (local on Mac)
    llm_provider: str = "gemini"
    ollama_model: str = "qwen2.5:7b"
    gemini_model: str = "gemini-3.5-flash-lite"
    google_api_key: str = ""

    # Email for NCBI PubMed API (required by NCBI usage policy)
    pubmed_email: str = "student@purdue.edu"

    # Default Lipinski's Rule of Five thresholds
    max_molecular_weight: float = 500.0
    max_logp: float = 5.0
    max_h_donors: int = 5
    max_h_acceptors: int = 10
    min_qed_score: float = 0.4

    # Agent self-reflection & memory settings
    max_reflection_iterations: int = 3
    chroma_persist_dir: str = "./chroma_memory"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()