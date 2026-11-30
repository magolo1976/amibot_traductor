@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 (
  echo ERROR: No se puede acceder a la carpeta del traductor.
  pause
  exit /b 1
)
echo === AmiBot Traductor - prueba local ===
echo Iniciando servidor en una ventana separada...
start "AmiBot llama-server" /D "%~dp0" cmd.exe /k iniciar-llama-windows.bat
echo.
echo Espera a que el servidor termine de cargar el modelo.
echo Si muestra un ERROR, copia el mensaje de la ventana del servidor.
echo.
echo Comprobacion opcional:
echo powershell -ExecutionPolicy Bypass -File verificar-llama.ps1
echo.
start "" "%~dp0local_translator.html"
exit /b 0
