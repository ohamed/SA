@echo off
setlocal

set "WORKINGDIRECTORY=C:\Users\oalan\Documents\Dev\GitHub\Papers"
set "VENV=C:\Users\oalan\Envs\cml-xgboost-research-py3119"

cd /d "%WORKINGDIRECTORY%"
call "%VENV%\Scripts\activate.bat"

rem optional sanity checks
python -V
where python

rem start Jupyter in this venv
jupyter notebook