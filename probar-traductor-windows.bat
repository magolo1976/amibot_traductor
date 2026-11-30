@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
if errorlevel 1 (
  echo ERROR: No se puede acceder a la carpeta del traductor.
  pause
  exit /b 1
)
set "ROOT=%~dp0"

set "MODEL="
if defined TRANSLATEGEMMA_MODEL if exist "%TRANSLATEGEMMA_MODEL%" set "MODEL=%TRANSLATEGEMMA_MODEL%"
if not defined MODEL if exist "%ROOT%modelos\translategemma-4b\modelo.gguf" set "MODEL=%ROOT%modelos\translategemma-4b\modelo.gguf"
if not defined MODEL (
  for /r "%ROOT%modelos" %%F in (*.gguf) do (
    if not defined MODEL set "MODEL=%%~fF"
  )
)
if not defined MODEL (
  echo ERROR: No hay ningun modelo .gguf dentro de modelos.
  echo Copia TranslateGemma 4B GGUF a la carpeta modelos.
  pause
  exit /b 2
)

set "SERVER_EXE="
if defined LLAMA_SERVER_EXE if exist "%LLAMA_SERVER_EXE%" set "SERVER_EXE=%LLAMA_SERVER_EXE%"
if not defined SERVER_EXE if exist "%ROOT%engine\bin\traductor-server.exe" set "SERVER_EXE=%ROOT%engine\bin\traductor-server.exe"
if not defined SERVER_EXE (
  echo ERROR: No se encuentra engine\bin\traductor-server.exe.
  echo Compila el servidor local desde engine\server o establece LLAMA_SERVER_EXE.
  pause
  exit /b 1
)

echo === AmiBot Traductor ===
echo Modelo:   "%MODEL%"
echo Motor:    "%SERVER_EXE%"
echo Servidor: http://127.0.0.1:8080/v1
echo Deja esta ventana abierta mientras traduces.
echo.

if /i not "%~1"=="--solo-servidor" (
  start "" "%ROOT%local_translator.html"
)

"%SERVER_EXE%" -m "%MODEL%" --host 127.0.0.1 --port 8080 --cors --alias translategemma-4b
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo El servidor termino con error (codigo %RC%).
  pause
)
exit /b %RC%
