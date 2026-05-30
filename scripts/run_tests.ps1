param(
    [string]$Compiler = "",
    [string]$BuildDir = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
if ([string]::IsNullOrWhiteSpace($BuildDir)) {
    $BuildDir = Join-Path $RepoRoot "build\tests"
}
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

function Resolve-Compiler {
    param([string]$Requested)

    if (-not [string]::IsNullOrWhiteSpace($Requested)) {
        if (Test-Path -LiteralPath $Requested) { return (Resolve-Path $Requested).Path }
        $Command = Get-Command $Requested -ErrorAction SilentlyContinue
        if ($Command) { return $Command.Source }
        throw "Compiler not found: $Requested"
    }

    $Candidates = @(
        "g++",
        "C:\Program Files (x86)\Dev-Cpp\MinGW64\bin\g++.exe"
    )

    foreach ($Candidate in $Candidates) {
        if (Test-Path -LiteralPath $Candidate) { return (Resolve-Path $Candidate).Path }
        $Command = Get-Command $Candidate -ErrorAction SilentlyContinue
        if ($Command) { return $Command.Source }
    }

    throw "No C++ compiler found. Install g++ or pass -Compiler <path-to-g++>."
}

$CompilerPath = Resolve-Compiler $Compiler
$ExePath = Join-Path $BuildDir "vector_topk_test.exe"
$SourcePath = Join-Path $RepoRoot "src\main.cpp"

Write-Host "Building with $CompilerPath"
& $CompilerPath -O2 -std=c++11 -march=native $SourcePath -o $ExePath
if ($LASTEXITCODE -ne 0) { throw "Build failed with exit code $LASTEXITCODE" }

$Cases = @(
    @{ Name = "sample"; Input = "examples\sample.in"; Expected = "examples\sample.out.expected" },
    @{ Name = "basic-queries"; Input = "tests\basic_queries.in"; Expected = "tests\basic_queries.out.expected" }
)

foreach ($Case in $Cases) {
    $InputPath = Join-Path $RepoRoot $Case.Input
    $ExpectedPath = Join-Path $RepoRoot $Case.Expected
    $ActualPath = Join-Path $BuildDir ($Case.Name + ".out")

    Write-Host "Running $($Case.Name)"
    & $ExePath $InputPath $ActualPath
    if ($LASTEXITCODE -ne 0) { throw "Case $($Case.Name) failed with exit code $LASTEXITCODE" }

        $Expected = (Get-Content -Raw -LiteralPath $ExpectedPath) -replace "`r`n", "`n"
    $Actual = (Get-Content -Raw -LiteralPath $ActualPath) -replace "`r`n", "`n"
    $Expected = $Expected.TrimEnd([char]10)
    $Actual = $Actual.TrimEnd([char]10)

    if ($Actual -ne $Expected) {
        Write-Host "Expected:"
        Get-Content -LiteralPath $ExpectedPath
        Write-Host "Actual:"
        Get-Content -LiteralPath $ActualPath
        throw "Case $($Case.Name) output mismatch"
    }
}

Write-Host "All tests passed."

