param(
    [Parameter(Mandatory = $true)][string]$ImagePath,
    [string]$Prompt = "Describe the image, then list any visible text.",
    [string]$BaseUrl = "http://127.0.0.1:8000",
    [string]$ApiToken = $env:API_TOKEN,
    [string]$Model = "local/vision",
    [int]$MaxOutputTokens = 256
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $ImagePath)) {
    throw "Image not found: $ImagePath"
}

$bytes = [System.IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $ImagePath))
$b64 = [System.Convert]::ToBase64String($bytes)
$type = switch -Regex ($ImagePath) { "\.jpe?g$" { "jpeg" } "\.webp$" { "webp" } default { "png" } }

$body = @{
    model = $Model
    max_tokens = $MaxOutputTokens
    messages = @(@{
        role = "user"
        content = @(
            @{ type = "text"; text = $Prompt },
            @{ type = "image_url"; image_url = @{ url = "data:image/$type;base64,$b64" } }
        )
    })
} | ConvertTo-Json -Depth 8

$headers = @{}
if ($ApiToken) {
    $headers["Authorization"] = "Bearer $ApiToken"
}

$response = Invoke-RestMethod -Uri "$BaseUrl/v1/chat/completions" -Method Post -ContentType "application/json" -Headers $headers -Body $body
Write-Host $response.choices[0].message.content
