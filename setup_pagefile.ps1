# 添加系统页面文件 (需要管理员权限)
$ErrorActionPreference = 'Stop'
$cs = Get-CimInstance Win32_ComputerSystem

if ($cs.AutomaticManagedPagefile) {
    Write-Output "ALREADY_MANAGED"
    exit 0
}

# 系统托管
Set-CimInstance -InputObject $cs -Property @{ AutomaticManagedPagefile = $true }

# 显式设置 16GB 初始 / 32GB 最大
$existing = Get-CimInstance Win32_PageFileSetting -ErrorAction SilentlyContinue
if (-not $existing) {
    New-CimInstance -ClassName Win32_PageFileSetting -Property @{
        Name         = 'C:\pagefile.sys'
        InitialSize  = 16384
        MaximumSize  = 32768
    } | Out-Null
}

Start-Sleep -Seconds 2
$pf = Get-CimInstance Win32_PageFileUsage -ErrorAction SilentlyContinue
Write-Output ("MANAGED=" + (Get-CimInstance Win32_ComputerSystem).AutomaticManagedPagefile)
if ($pf) {
    Write-Output ("PAGEFILE=" + $pf.Name + " allocated=" + $pf.AllocatedBaseSize + "MB")
} else {
    Write-Output "PAGEFILE=pending (takes effect after reboot)"
}
