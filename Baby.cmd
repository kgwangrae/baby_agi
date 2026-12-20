@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if "%~1"=="" if /i "%CONDA_DEFAULT_ENV%"=="baby_agi" goto active
set "PATH=%PATH%;%USERPROFILE%\miniforge3\condabin;%LOCALAPPDATA%\miniforge3\condabin;%ProgramData%\miniforge3\condabin;%USERPROFILE%\miniconda3\condabin;%USERPROFILE%\anaconda3\condabin"
where conda >nul 2>&1 || goto missing
if /i "%~1"=="install" goto install
if /i "%~1"=="update" goto update
if not "%~1"=="" exit /b 1
call conda run --no-capture-output -n baby_agi python app.py
goto done
:install
call conda env create -f environment_windows.yml
if errorlevel 1 exit /b 1
goto browser
:update
call conda env update -n baby_agi -f environment_windows.yml
if errorlevel 1 exit /b 1
:browser
call conda run --no-capture-output -n baby_agi python prepare_models.py browser
exit /b %errorlevel%
:active
python app.py
goto done
:missing
echo Conda not found. Install Miniforge if needed, then open Miniforge Prompt in this folder.
echo Run Baby.cmd install for first-time setup, Baby.cmd update to update, or Baby.cmd to start.
pause
exit /b 1
:done
if errorlevel 1 pause
