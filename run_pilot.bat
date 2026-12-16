@echo off
cd /d %~dp0
if not exist logs mkdir logs
python -m malamea.runner --config config_pilot.json --stage discovery
