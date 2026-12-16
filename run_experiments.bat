@echo off
REM Runs all discovery runs and then the final evaluation. Safe to restart: finished work is skipped.
cd /d %~dp0
if not exist logs mkdir logs
python -m malamea.runner --config config.json >> logs\run.log 2>&1
