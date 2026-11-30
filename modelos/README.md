# Modelos locales — AmiBot Traductor

El motor de inferencia es **llama.cpp** (`llama-server`), **no Ollama**. El modelo inicial es **TranslateGemma 4B** en formato **GGUF compatible**.

## Estructura local

```text
amibot_traductor/
  local_translator.html
  iniciar-llama-windows.bat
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

1. Descarga la versión de llama.cpp adecuada para tu CPU/GPU desde sus releases oficiales.
2. Extrae los binarios en una carpeta local, por ejemplo `llama.cpp/`, al lado de `modelos/`. Debe existir `llama-server.exe`.
3. Descarga un GGUF compatible y guárdalo en `modelos/translategemma-4b/modelo.gguf`.
4. Ejecuta `iniciar-llama-windows.bat` desde la raíz del repositorio. Si los binarios están en otro lugar, configura `LLAMA_SERVER_EXE` con la ruta absoluta.
5. Comprueba `http://127.0.0.1:8080/v1/models`. El traductor utiliza `http://localhost:8080/v1`.

El script se detiene con un error claro si falta el ejecutable o el modelo. La conexión y la traducción real deben probarse en el equipo destino. Para abrir el HTML desde el navegador, puede ser necesario habilitar CORS en el servidor local; el script usa `--host 127.0.0.1` y `--port 8080`. No expongas el servidor en una IP pública.

Los modelos, binarios y datos descargados se mantienen fuera de Git mediante `.gitignore`.