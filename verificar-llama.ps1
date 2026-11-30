# Comprobacion local de llama-server sin dependencias externas.
$ErrorActionPreference = 'Stop'
$base = 'http://127.0.0.1:8080'
try {
    $models = Invoke-RestMethod -Uri "$base/v1/models" -Method Get -TimeoutSec 15
    if (-not $models.data -or -not $models.data[0].id) { throw 'El servidor no devuelve modelos en /v1/models.' }
    $id = [string]$models.data[0].id
    Write-Host "OK: servidor disponible; modelo: $id"
    $body = @{
        model = $id
        messages = @(
            @{ role = 'system'; content = 'Translate the user text into English. Return only the translation.' },
            @{ role = 'user'; content = 'Hola, buenos dias.' }
        )
        temperature = 0
        stream = $false
        max_tokens = 100
    } | ConvertTo-Json -Depth 6
    $reply = Invoke-RestMethod -Uri "$base/v1/chat/completions" -Method Post -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) -ContentType 'application/json; charset=utf-8' -TimeoutSec 180
    $answer = [string]$reply.choices[0].message.content
    if ([string]::IsNullOrWhiteSpace($answer)) { throw 'La respuesta del modelo esta vacia.' }
    Write-Host "OK: respuesta de traduccion recibida: $answer"
    Write-Host 'La calidad de la traduccion y la integracion del navegador requieren pruebas adicionales.'
    exit 0
} catch {
    Write-Error "FALLO: $($_.Exception.Message)"
    exit 1
}
