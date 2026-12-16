@echo off
REM Offline test of the whole pipeline with a fake LLM (no Ollama needed). Takes about one minute.
cd /d %~dp0
python -m malamea.runner --config config_mock.json
python -m malamea.analysis --config config_mock.json --out analysis_mock
