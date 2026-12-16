@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if /i "%CONDA_DEFAULT_ENV%"=="baby_agi" goto active
set "PATH=%PATH%;%USERPROFILE%\miniforge3\condabin;%LOCALAPPDATA%\miniforge3\condabin;%ProgramData%\miniforge3\condabin;%USERPROFILE%\miniconda3\condabin;%USERPROFILE%\anaconda3\condabin"
where conda >nul 2>&1 || goto missing
call conda run --no-capture-output -n baby_agi python app.py
goto done
:active
python app.py
goto done
:missing
echo Open Miniforge Prompt in this folder. Run conda activate baby_agi, then python app.py.
pause
exit /b 1
:done
if errorlevel 1 pause
