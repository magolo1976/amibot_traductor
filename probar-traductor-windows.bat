@echo off
setlocal
cd /d "%~dp0"
echo === AmiBot Traductor - prueba local ===
echo El servidor se abrira en otra ventana.
start "AmiBot llama-server" cmd /k "call ""%~dp0iniciar-llama-windows.bat"""
echo.
echo Espera a que el servidor indique que el modelo esta cargado.
echo Despues abre local_translator.html y elige llama.cpp en http://localhost:8080/v1
echo.
echo Para comprobar el servidor desde PowerShell:
echo powershell -ExecutionPolicy Bypass -File ".\verificar-llama.ps1"
echo.
start "" "%~dp0local_translator.html"
exit /b 0
