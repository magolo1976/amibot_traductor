@echo off
setlocal
cd /d "%~dp0"
set "MODEL=%~dp0modelos\translategemma-4b\modelo.gguf"
if not defined LLAMA_SERVER_EXE set "LLAMA_SERVER_EXE=%~dp0llama.cpp\llama-server.exe"
if not exist "%LLAMA_SERVER_EXE%" (
  echo ERROR: No se encuentra llama-server.exe: "%LLAMA_SERVER_EXE%"
  echo Descarga llama.cpp desde https://github.com/ggml-org/llama.cpp/releases
  exit /b 1
)
if not exist "%MODEL%" (
  echo ERROR: No se encuentra el modelo GGUF: "%MODEL%"
  echo Consulta modelos\README.md para descargar y colocar el modelo.
  exit /b 2
)
echo Iniciando llama-server local en http://127.0.0.1:8080
"%LLAMA_SERVER_EXE%" -m "%MODEL%" --host 127.0.0.1 --port 8080 --alias translategemma-4b
exit /b %ERRORLEVEL%
