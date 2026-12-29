#!/bin/bash
docker run --rm \
  -v $(pwd):/app \
  -w /app \
  python:3.11-slim \
  bash -c "pip install pytest pytest-asyncio pytest-cov pytest-mock sqlalchemy 'alembic==1.18.4' 'python-telegram-bot==21.3' ccxt httpx 'pandas==2.3.3' 'numpy==1.26.4' tables 'scikit-learn==1.9.0' scipy -q && python -m pytest tests/ tests/research/ tests/test_import_boundary.py -v --cov --cov-report=term-missing --cov-report=json:coverage.json --junit-xml=report.xml"