from setuptools import setup, find_packages

setup(
    name="InferMultiX",
    version="0.1.0",
    description="A Universal AI Service Framework",
    author="jasbloom",
    author_email="zhouyj2366@gmail.com",
    url="https://github.com/Jasmine66Bloom/InferMultiX",
    packages=find_packages(exclude=["tests", "tests.*", "examples", "examples.*"]),
    install_requires=[
        "fastapi>=0.104.1",
        "uvicorn>=0.24.0",
        "pydantic>=2.4.2",
        "pydantic-settings>=2.0.3",
        "numpy>=1.26.1",
        "pillow>=10.1.0",
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "python-multipart>=0.0.6",
        "python-json-logger>=2.0.0",
        "prometheus-client>=0.17.0",
        "redis>=5.0.0",
        "PyYAML>=6.0.1",
        "ultralytics>=8.0.196",
        "python-jose>=3.3.0",
        "passlib>=1.7.4",
        "python-dotenv>=1.0.0",
        "httpx>=0.25.1"
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-asyncio>=0.21.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "mypy>=1.5.0",
            "flake8>=6.1.0"
        ]
    },
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
