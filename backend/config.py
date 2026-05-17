from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    opensearch_url: str = "http://localhost:9200"
    vllm_url: str = "http://localhost:8000"
    vllm_api_key: str = "secret"
    vllm_enabled: bool = False
    embed_model: str = "intfloat/multilingual-e5-large"
    index_name: str = "hr_resumes"
    top_k_candidates: int = 20
    log_level: str = "info"

    # Scoring weights (must sum to 1.0)
    weight_semantic: float = 0.40
    weight_skills: float = 0.35
    weight_experience: float = 0.15
    weight_education: float = 0.10

    class Config:
        env_file = ".env"


settings = Settings()
