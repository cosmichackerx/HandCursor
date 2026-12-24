Set-Location -Path $PSScriptRoot
# The libraries are installed for Python 3.15; plain python may be another version.
py -3.15 -c 'pass' 2>$null
if ($LASTEXITCODE -eq 0) { py -3.15 main.py } else { python main.py }
