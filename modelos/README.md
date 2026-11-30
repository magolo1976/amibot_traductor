# Modelos locales

Esta carpeta está reservada para los modelos del traductor. El modelo inicial es **TranslateGemma 4B**, cuyo identificador en Ollama es `translategemma:4b`.

- Página oficial del modelo: https://ollama.com/library/translategemma:4b
- Descarga e instalación con Ollama: `ollama pull translategemma:4b`
- Ejecución: `ollama run translategemma:4b`
- Tamaño aproximado de la variante Q4_K_M: 3,3 GB.

**Importante:** Ollama almacena sus modelos en su propio directorio de datos; `ollama pull` **no** coloca los pesos en esta carpeta. Para almacenar los datos del modelo dentro de `modelos/`, hay que configurar la ubicación de almacenamiento de Ollama (por ejemplo, con `OLLAMA_MODELS`) antes de descargarlo. La aplicación HTML actual se conecta a Ollama por HTTP y selecciona el modelo por su identificador; no abre directamente archivos de pesos desde esta carpeta.

No subir pesos de varios gigabytes al repositorio Git. La carpeta contiene documentación y podrá albergar archivos locales de modelos cuando se configure ese modo de ejecución.
