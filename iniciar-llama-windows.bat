@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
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
  exit /b 2
)
if not defined LLAMA_SERVER_EXE (
  if exist "%ROOT%llama.cpp\llama-server.exe" set "LLAMA_SERVER_EXE=%ROOT%llama.cpp\llama-server.exe"
)
if not defined LLAMA_SERVER_EXE (
  if exist "%ROOT%engine\bin\llama-server.exe" set "LLAMA_SERVER_EXE=%ROOT%engine\bin\llama-server.exe"
)
if not defined LLAMA_SERVER_EXE (
  for /f "delims=" %%F in ('where llama-server.exe 2^>nul') do if not defined LLAMA_SERVER_EXE set "LLAMA_SERVER_EXE=%%F"
)
if not defined LLAMA_SERVER_EXE (
  echo Instalando llama.cpp oficial para Windows x64 CPU...
  powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%tools\instalar-llama-windows.ps1"
  if exist "%ROOT%llama.cpp\llama-server.exe" set "LLAMA_SERVER_EXE=%ROOT%llama.cpp\llama-server.exe"
)
if not defined LLAMA_SERVER_EXE (
  echo ERROR: No se encuentra llama-server.exe.
  echo Coloca el ejecutable y sus DLL en llama.cpp\, o establece LLAMA_SERVER_EXE.
  echo Descarga oficial: https://github.com/ggml-org/llama.cpp/releases
  exit /b 1
)
if not exist "%LLAMA_SERVER_EXE%" (
  echo ERROR: No existe "%LLAMA_SERVER_EXE%"
  exit /b 1
)
echo Modelo: "%MODEL%"
echo Motor: "%LLAMA_SERVER_EXE%"
echo Servidor: http://127.0.0.1:8080
echo Deja esta ventana abierta mientras traduces.
"%LLAMA_SERVER_EXE%" -m "%MODEL%" --host 127.0.0.1 --port 8080 --cors --alias translategemma-4b
exit /b %ERRORLEVEL%
