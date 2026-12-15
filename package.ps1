param(
    [string]$Version = '',
    [ValidateSet('Release', 'Debug')]
    [string]$Config = 'Release',
    [switch]$IncludePdb
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

# Derive version from CMakeLists.txt by default so package name never drifts from binary metadata.
$cmakePath = Join-Path $root 'CMakeLists.txt'
$cmakeText = Get-Content -LiteralPath $cmakePath -Raw
if ($cmakeText -notmatch 'project\s*\(\s*SkyrimCPUOptimizations\s+VERSION\s+(\d+\.\d+\.\d+)') {
    throw "Could not parse project VERSION from $cmakePath"
}
$cmakeVersion = $Matches[1]
if ([string]::IsNullOrWhiteSpace($Version)) {
    $Version = $cmakeVersion
}
if ($Version -notmatch '^\d+\.\d+\.\d+$') {
    throw "Invalid -Version '$Version' (expected semantic version X.Y.Z)"
}
if ($Version -ne $cmakeVersion) {
    throw "Requested -Version '$Version' does not match CMakeLists.txt VERSION '$cmakeVersion'"
}

$dllSrc = Join-Path $root "build\$Config\SkyrimCPUOptimizations.dll"
$pdbSrc = Join-Path $root "build\$Config\SkyrimCPUOptimizations.pdb"
$iniSrc = Join-Path $root 'data\SkyrimCPUOptimizations.ini'
$readmeSrc = Join-Path $root 'README.md'
$licenseSrc = Join-Path $root 'LICENSE'

if (-not (Test-Path -LiteralPath $dllSrc)) {
    throw "Build artifact missing: $dllSrc. Run .\build.ps1 first."
}

# Refuse to package a stale DLL if any source file or CMakeLists.txt is newer than the built DLL.
$dllTime = (Get-Item -LiteralPath $dllSrc).LastWriteTimeUtc
$newerSrc = Get-ChildItem -LiteralPath (Join-Path $root 'src') -Recurse -File |
    Where-Object { $_.LastWriteTimeUtc -gt $dllTime }
if ((Get-Item -LiteralPath $cmakePath).LastWriteTimeUtc -gt $dllTime) {
    $newerSrc = @($newerSrc) + (Get-Item -LiteralPath $cmakePath)
}
if ($newerSrc) {
    $names = ($newerSrc | Select-Object -First 5 | ForEach-Object { $_.Name }) -join ', '
    throw "Built DLL is older than source files ($names). Re-run .\build.ps1 first."
}

# Verify embedded SKSE exports, stripped CodeView PDB path, MSF PDB Info Stream GUID+Age,
# and zero local workstation path leaks in packaged binaries.
$parts = $Version.Split('.') | ForEach-Object { [int]$_ }
$expectedPacked = ($parts[0] -shl 24) -bor ($parts[1] -shl 16) -bor ($parts[2] -shl 8)
$checkPdbLeaks = if ($IncludePdb) { '1' } else { '0' }
$pyCheck = @"
import os, pefile, struct, sys

dll_path = sys.argv[1]
expected_ver = int(sys.argv[2])
pdb_path = sys.argv[3]
check_pdb_leaks = (sys.argv[4] == '1')
username = os.environ.get('USERNAME', '')

def scan_leaks(path, label):
    data = open(path, 'rb').read()
    low = data.lower()
    needles = [b'users\\', b'users/', b'c:\\', b'd:\\', b'e:\\']
    if username and len(username) >= 3:
        needles.append(('users\\' + username.lower()).encode('ascii', 'ignore'))
    for n in needles:
        if n in low:
            raise SystemExit(f'{label} contains private/local string {n!r}')
        utf16 = n.decode('ascii').encode('utf-16le')
        if utf16 in low:
            raise SystemExit(f'{label} contains UTF-16 private/local string {n!r}')

def read_pdb_info_guid_age(path):
    raw = open(path, 'rb').read()
    magic = b'Microsoft C/C++ MSF 7.00\r\n\x1aDS\x00\x00\x00'
    if not raw.startswith(magic):
        raise SystemExit('PDB is not a valid MSF 7.00 file')
    block_size, _, num_blocks, num_dir_bytes, _, block_map_addr = struct.unpack_from('<IIIIII', raw, 32)
    dir_blocks = (num_dir_bytes + block_size - 1) // block_size
    bm_off = block_map_addr * block_size
    dir_indices = struct.unpack_from(f'<{dir_blocks}I', raw, bm_off)
    dir_data = b''.join(raw[idx * block_size:(idx + 1) * block_size] for idx in dir_indices)[:num_dir_bytes]
    num_streams = struct.unpack_from('<I', dir_data, 0)[0]
    stream_sizes = struct.unpack_from(f'<{num_streams}I', dir_data, 4)
    off = 4 + 4 * num_streams
    # Skip stream 0 (old directory), read stream 1 (PDB Info Stream)
    s0_blocks = (stream_sizes[0] + block_size - 1) // block_size if stream_sizes[0] != 0xFFFFFFFF else 0
    off += 4 * s0_blocks
    s1_size = stream_sizes[1]
    s1_blocks = (s1_size + block_size - 1) // block_size
    s1_indices = struct.unpack_from(f'<{s1_blocks}I', dir_data, off)
    s1_data = b''.join(raw[idx * block_size:(idx + 1) * block_size] for idx in s1_indices)[:s1_size]
    ver, sig, age = struct.unpack_from('<III', s1_data, 0)
    guid = s1_data[12:28]
    return guid, age

pe = pefile.PE(dll_path)
export_names = set()
found_ver = False
for exp in pe.DIRECTORY_ENTRY_EXPORT.symbols:
    if exp.name:
        export_names.add(exp.name.decode('ascii', errors='replace'))
    if exp.name == b'SKSEPlugin_Version':
        off = pe.get_offset_from_rva(exp.address)
        data = pe.__data__[off:off+0x350]
        dv, pv = struct.unpack_from('<II', data, 0)
        vex, vi = struct.unpack_from('<II', data, 772)
        if dv != 1:
            raise SystemExit(f'bad dataVersion {dv}')
        if pv != expected_ver:
            raise SystemExit(f'DLL pluginVersion 0x{pv:08X} != expected 0x{expected_ver:08X}')
        if vex != 1:
            raise SystemExit(f'expected versionIndependenceEx=0x1, got 0x{vex:X}')
        if vi != 2:
            raise SystemExit(f'expected versionIndependence=0x2 (Signatures), got 0x{vi:X}')
        found_ver = True

for req in ('SKSEPlugin_Version', 'SKSEPlugin_Query', 'SKSEPlugin_Load'):
    if req not in export_names:
        raise SystemExit(f'Required export missing: {req}')
if not found_ver:
    raise SystemExit('SKSEPlugin_Version export missing')

# Check TLS template size is minimal (lazy heap allocation keeps idle-thread overhead tiny).
tls_dir = pe.OPTIONAL_HEADER.DATA_DIRECTORY[pefile.DIRECTORY_ENTRY['IMAGE_DIRECTORY_ENTRY_TLS']]
if tls_dir.VirtualAddress and tls_dir.Size:
    toff = pe.get_offset_from_rva(tls_dir.VirtualAddress)
    s_va, e_va = struct.unpack_from('<QQ', pe.__data__, toff)
    tls_sz = e_va - s_va
    if tls_sz > 4096:
        raise SystemExit(f'DLL TLS template unexpectedly large: {tls_sz} bytes')
    print(f'DLL TLS template size: {tls_sz} bytes')

scan_leaks(dll_path, 'DLL')

cv_entries = [d for d in getattr(pe, 'DIRECTORY_ENTRY_DEBUG', []) if d.struct.Type == 2]
if cv_entries:
    raw_cv = pe.__data__[cv_entries[0].struct.PointerToRawData:cv_entries[0].struct.PointerToRawData + cv_entries[0].struct.SizeOfData]
    if raw_cv[:4] != b'RSDS':
        raise SystemExit('unexpected CodeView signature')
    cv_guid = raw_cv[4:20]
    cv_age = struct.unpack_from('<I', raw_cv, 20)[0]
    cv_pdb_name = raw_cv[24:].split(b'\x00', 1)[0].decode('utf-8', errors='replace')
    if cv_pdb_name != 'SkyrimCPUOptimizations.pdb':
        raise SystemExit(f'Unexpected CodeView PDB path (expected SkyrimCPUOptimizations.pdb): {cv_pdb_name!r}')
    if pdb_path and os.path.isfile(pdb_path):
        pdb_guid, pdb_age = read_pdb_info_guid_age(pdb_path)
        if pdb_guid != cv_guid or pdb_age != cv_age:
            raise SystemExit(f'PDB Info Stream mismatch (age pdb={pdb_age} vs dll={cv_age})')
        if check_pdb_leaks:
            scan_leaks(pdb_path, 'PDB')
"@
& python -c $pyCheck $dllSrc $expectedPacked $pdbSrc $checkPdbLeaks
if ($LASTEXITCODE -ne 0) { throw "DLL metadata verification failed" }

$distDir = [System.IO.Path]::GetFullPath((Join-Path $root 'dist'))
New-Item -ItemType Directory -Force $distDir | Out-Null
$stageDir = [System.IO.Path]::GetFullPath((Join-Path $distDir "stage-$Version"))
if (-not $stageDir.StartsWith($distDir + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing unsafe stage path outside dist: $stageDir"
}

$pluginsDir = Join-Path $stageDir 'SKSE\Plugins'
if (Test-Path -LiteralPath $stageDir) { Remove-Item -LiteralPath $stageDir -Recurse -Force }
New-Item -ItemType Directory -Force $pluginsDir | Out-Null

Copy-Item -LiteralPath $dllSrc -Destination (Join-Path $pluginsDir 'SkyrimCPUOptimizations.dll')
Copy-Item -LiteralPath $iniSrc -Destination (Join-Path $pluginsDir 'SkyrimCPUOptimizations.ini')
Copy-Item -LiteralPath $readmeSrc -Destination (Join-Path $pluginsDir 'SkyrimCPUOptimizations_README.txt')
Copy-Item -LiteralPath $licenseSrc -Destination (Join-Path $pluginsDir 'SkyrimCPUOptimizations_LICENSE.txt')

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

function New-PosixZip {
    param(
        [Parameter(Mandatory)][string]$DestinationPath,
        [Parameter(Mandatory)][hashtable]$Entries
    )
    if (Test-Path -LiteralPath $DestinationPath) { Remove-Item -LiteralPath $DestinationPath -Force }
    $zip = [System.IO.Compression.ZipFile]::Open($DestinationPath, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($entryName in ($Entries.Keys | Sort-Object)) {
            $posixName = $entryName -replace '\\', '/'
            if ($posixName.Contains('\')) { throw "Non-POSIX ZIP entry name: $posixName" }
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $zip,
                $Entries[$entryName],
                $posixName,
                [System.IO.Compression.CompressionLevel]::Optimal
            ) | Out-Null
        }
    } finally {
        $zip.Dispose()
    }
}

$zipPath = Join-Path $distDir "SkyrimCPUOptimizations-$Version.zip"
New-PosixZip -DestinationPath $zipPath -Entries @{
    'SKSE/Plugins/SkyrimCPUOptimizations.dll'         = (Join-Path $pluginsDir 'SkyrimCPUOptimizations.dll')
    'SKSE/Plugins/SkyrimCPUOptimizations.ini'         = (Join-Path $pluginsDir 'SkyrimCPUOptimizations.ini')
    'SKSE/Plugins/SkyrimCPUOptimizations_README.txt'  = (Join-Path $pluginsDir 'SkyrimCPUOptimizations_README.txt')
    'SKSE/Plugins/SkyrimCPUOptimizations_LICENSE.txt' = (Join-Path $pluginsDir 'SkyrimCPUOptimizations_LICENSE.txt')
}

$pdbZip = Join-Path $distDir "SkyrimCPUOptimizations-$Version-PDB.zip"
if ($IncludePdb -and (Test-Path -LiteralPath $pdbSrc)) {
    New-PosixZip -DestinationPath $pdbZip -Entries @{
        'SkyrimCPUOptimizations.pdb' = $pdbSrc
    }
} elseif (Test-Path -LiteralPath $pdbZip) {
    Remove-Item -LiteralPath $pdbZip -Force
}

Remove-Item -LiteralPath $stageDir -Recurse -Force

Get-Item -LiteralPath $zipPath | Select-Object Name, Length, LastWriteTime
Write-Host "ZIP SHA-256: $((Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash)"
Write-Host "DLL SHA-256: $((Get-FileHash -LiteralPath $dllSrc -Algorithm SHA256).Hash)"
