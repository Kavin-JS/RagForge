from setuptools import setup, find_packages

setup(
    name="advanced-rag",
    version="0.1.0",
    description="Production-grade Retrieval-Augmented Generation system",
    packages=find_packages(where="."),
    python_requires=">=3.9",
    install_requires=[
        "anthropic>=0.20.0",
        "sentence-transformers>=2.6.0",
        "faiss-cpu",
        "rank-bm25",
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "loguru",
        "aiohttp",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "mypy", "ruff"],
    },
)
