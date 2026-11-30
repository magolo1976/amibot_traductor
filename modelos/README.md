# Modelos locales — AmiBot Traductor

El motor de inferencia es **llama.cpp** (`llama-server`), **no Ollama**. El modelo inicial es **TranslateGemma 4B** en formato **GGUF compatible**.

## Estructura local

```text
amibot_traductor/
  local_translator.html
  probar-traductor-windows.bat
  engine/
    bin/
      traductor-server.exe
      llm_comms.dll
  modelos/
    translategemma-4b/
      modelo.gguf
```

El archivo `modelo.gguf` se descarga por separado; **no está incluido en GitHub**. Es necesario elegir una conversión GGUF fiable y comprobar que sea compatible con la versión de llama.cpp y con la plantilla de chat de TranslateGemma. No confundir los pesos originales de Hugging Face con un GGUF ejecutable directamente.

- Motor oficial y código fuente: https://github.com/ggml-org/llama.cpp
- Binarios oficiales de llama.cpp (releases): https://github.com/ggml-org/llama.cpp/releases
- Modelo original de referencia: https://huggingface.co/google/translategemma-4b-it
- Búsqueda de conversiones GGUF: https://huggingface.co/models?search=translategemma%204b%20gguf

**No se ha validado todavía una conversión GGUF específica.** Por eso no se proporciona una URL directa de un archivo de terceros como si fuera oficial.

## Windows

1. Verifica que exista `engine\bin\traductor-server.exe` (junto con `llm_comms.dll`).
2. Coloca un modelo `.gguf` compatible dentro de `modelos/` (por ejemplo `modelos/translategemma-4b-it-Q4_K_M.gguf` o `modelos/translategemma-4b/modelo.gguf`).
3. Ejecuta `probar-traductor-windows.bat` desde la raíz del repositorio (puedes pasar `--solo-servidor` si no quieres abrir el navegador automáticamente). Si deseas usar otro binario, configura `LLAMA_SERVER_EXE` con la ruta absoluta.
4. Comprueba `http://127.0.0.1:8080/v1/models`. El traductor utiliza `http://127.0.0.1:8080/v1`.

El script se detiene con un error claro si falta el ejecutable o el modelo. La conexión y la traducción real deben probarse en el equipo destino. Para abrir el HTML desde el navegador, puede ser necesario habilitar CORS en el servidor local; el script usa `--host 127.0.0.1` y `--port 8080`. No expongas el servidor en una IP pública.

Los modelos, binarios y datos descargados se mantienen fuera de Git mediante `.gitignore`.

## Verificación por etapas

Con `llama-server` abierto en otra ventana, ejecuta desde la raíz del repositorio:

```powershell
powershell -ExecutionPolicy Bypass -File .\verificar-llama.ps1
```

El comprobador hace dos peticiones reales al servidor local: `GET /v1/models` para confirmar que hay un modelo cargado y `POST /v1/chat/completions` con una frase breve en español. Una respuesta no vacía confirma que la API genera texto, **no** que el modelo traduzca correctamente ni que el navegador esté integrado. Comprueba manualmente que el resultado significa «Good morning» (o equivalente) antes de continuar.

Después, abre `local_translator.html`, selecciona el proveedor local en `http://localhost:8080/v1` y el modelo que devuelve el servidor. Traduce una frase corta y comprueba el resultado. No se considera validado hasta completar esta prueba en el navegador.

### Diagnóstico

- **No se encuentra llama-server.exe**: revisa la ruta de los binarios o configura `LLAMA_SERVER_EXE`.
- **No se encuentra modelo.gguf**: coloca un GGUF compatible en la ruta indicada. El archivo no se descarga automáticamente.
- **Error de conexión en PowerShell**: confirma que `llama-server` sigue abierto, que escucha en el puerto 8080 y que no ha fallado al cargar el GGUF.
- **GET /v1/models funciona, pero la traducción falla**: comprueba el log de `llama-server`, la compatibilidad de la plantilla de chat y la versión de llama.cpp.
- **PowerShell funciona, pero el navegador falla**: comprueba la consola del navegador y la política CORS del servidor. Una llamada HTTP exitosa desde PowerShell no garantiza que el navegador permita esa misma llamada.
- **Respuesta vacía, en idioma equivocado o con instrucciones añadidas**: la API puede estar operativa sin que la calidad de traducción sea satisfactoria; revisa modelo, plantilla y configuración.

**Límite de la verificación:** estos pasos son instrucciones y comprobaciones preparadas; todavía no se han ejecutado con el modelo en el ordenador del usuario.
