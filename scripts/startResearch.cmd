@echo off
setlocal

set "WORKINGDIRECTORY=C:\Users\%USERNAME%\Documents\Dev\GitHub\Papers"
set "VENV=C:\Users\%USERNAME%\Envs\cml-xgboost-research-py3119"

cd /d "%WORKINGDIRECTORY%"
call "%VENV%\Scripts\activate.bat"

rem optional sanity checks
python -V
where python

rem start Jupyter in this venv
jupyter notebook