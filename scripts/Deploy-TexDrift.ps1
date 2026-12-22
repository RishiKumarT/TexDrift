[CmdletBinding(DefaultParameterSetName='Release')]
param(
    [Parameter(Mandatory, ParameterSetName='Release')]
    [ValidatePattern('^[0-9a-f]{40}$')][string]$Commit,
    [Parameter(Mandatory, ParameterSetName='Rollback')][switch]$Rollback,
    [ValidatePattern('^ghcr\.io/[a-z0-9_.-]+/[a-z0-9_.-]+$')]
    [string]$Registry = 'ghcr.io/rishikumart/texdrift'
)

$ErrorActionPreference = 'Stop'
function Invoke-Docker([string[]]$DockerArgs) {
    & docker @DockerArgs
    if ($LASTEXITCODE -ne 0) { throw "Docker command failed: $($DockerArgs -join ' ')" }
}
function Resolve-Image([string]$Ref, [string]$Revision, [string]$ExpectedRepo) {
    Invoke-Docker @('pull', $Ref) | Out-Host
    $image = (Invoke-Docker @('image', 'inspect', $Ref) | Out-String | ConvertFrom-Json)[0]
    if ($image.Config.Labels.'org.opencontainers.image.revision' -ne $Revision) {
        throw "Unexpected image revision for $Ref"
    }
    $digest = @($image.RepoDigests | Where-Object { $_ -like "$ExpectedRepo@sha256:*" })
    if ($digest.Count -ne 1) { throw "Expected one repository digest for $Ref" }
    $digest[0]
}

Push-Location (Join-Path $PSScriptRoot '..')
try {
    $directory = 'data/deployment'
    $record = Join-Path $directory 'application.json'
    $prior = if (Test-Path -LiteralPath $record) { Get-Content -LiteralPath $record -Raw | ConvertFrom-Json }
    if ($Rollback) {
        if (-not $prior.previous.commit) { throw 'No previous verified GHCR application release is recorded.' }
        $target = $prior.previous
        $Commit = $target.commit
        $backendRef = $target.backend
        $frontendRef = $target.frontend
    } else {
        $backendRef = "$Registry-backend:sha-$Commit"
        $frontendRef = "$Registry-frontend:sha-$Commit"
    }
    $backend = Resolve-Image $backendRef $Commit "$Registry-backend"
    $frontend = Resolve-Image $frontendRef $Commit "$Registry-frontend"
    $env:TEXDRIFT_BACKEND_IMAGE = $backend
    $env:TEXDRIFT_FRONTEND_IMAGE = $frontend
    $env:TEXDRIFT_RELEASE = $Commit
    $compose = @('compose', '-f', 'compose.yaml', '-f', 'compose.release.yaml')
    $current = (Invoke-Docker ($compose + @('exec','-T','postgres','psql','-v','ON_ERROR_STOP=1',
        '-U','texdrift','-d','texdrift','-Atc','SELECT version_num FROM alembic_version')) | Out-String).Trim()
    $line = (Invoke-Docker @('run','--rm','--network','none',$backend,'alembic','heads') | Out-String).Trim()
    if ($line -notmatch '^([a-zA-Z0-9_]+) \(head\)$') { throw 'Release must have one migration head.' }
    $head = $Matches[1]
    if ($Rollback -and $current -ne $head) {
        throw "Rollback blocked: database is at $current and target expects $head. No schema was changed."
    }
    if (-not $Rollback -and $current -ne $head) {
        # Resolve the current revision with the target image before stopping services.
        Invoke-Docker @('run','--rm','--network','none',$backend,'alembic','show',$current) | Out-Null
        $ancestors = Invoke-Docker @('run','--rm','--network','none',$backend,'alembic','history','-r',"base:$head")
        if (-not ($ancestors -match [regex]::Escape("-> $current "))) {
            throw "Migration $current is outside the target release lineage."
        }
        Invoke-Docker ($compose + @('stop','-t','420','api','worker','frontend')) | Out-Host
        Invoke-Docker ($compose + @('run','--rm','--no-deps','migrate')) | Out-Host
    }
    Invoke-Docker ($compose + @('up','-d','--no-deps','--no-build','--wait','--wait-timeout','450',
        'api','worker','frontend')) | Out-Host
    $verified = (Invoke-Docker ($compose + @('exec','-T','postgres','psql','-v','ON_ERROR_STOP=1',
        '-U','texdrift','-d','texdrift','-Atc','SELECT version_num FROM alembic_version')) | Out-String).Trim()
    if ($verified -ne $head) { throw 'Deployed migration differs from the release head.' }
    $apiHealth = Invoke-Docker ($compose + @('exec','-T','api','python','-c',
        "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/version', timeout=5).read().decode())"))
    if (($apiHealth | ConvertFrom-Json).release -ne $Commit) { throw 'API reports the wrong application release.' }
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    $deployed = @{commit=$Commit; backend=$backend; frontend=$frontend; schema=$head;
        verified_at=[DateTime]::UtcNow.ToString('o')}
    $previous = $null
    if ($prior.current.commit -and $prior.current.commit -ne $Commit) {
        $previous = $prior.current
    } elseif ($prior.previous.commit) {
        $previous = $prior.previous
    }
    $temporary = "$record.partial"
    [IO.File]::WriteAllText((Join-Path (Get-Location) $temporary),
        (@{current=$deployed; previous=$previous} | ConvertTo-Json -Depth 5), [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $temporary -Destination $record -Force
    Write-Output "Application $Commit deployed at schema $head."
} finally {
    Remove-Item Env:TEXDRIFT_BACKEND_IMAGE,Env:TEXDRIFT_FRONTEND_IMAGE,Env:TEXDRIFT_RELEASE -ErrorAction SilentlyContinue
    Pop-Location
}
