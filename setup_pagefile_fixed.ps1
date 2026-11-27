# 固定页面文件为 16GB / 32GB (需要管理员权限)
$ErrorActionPreference = 'Continue'

Write-Output "=== Before ==="
Get-CimInstance Win32_PageFileUsage -ErrorAction SilentlyContinue |
    Select-Object Name, AllocatedBaseSize | Format-List

# 关闭系统托管
$cs = Get-CimInstance Win32_ComputerSystem
if ($cs.AutomaticManagedPagefile) {
    wmic computersystem set AutomaticManagedPagefile=False
}

# 建立/更新显式页面文件
$existing = Get-CimInstance Win32_PageFileSetting -ErrorAction SilentlyContinue
if ($existing) {
    foreach ($e in $existing) {
        wmic pagefileset where "name='$($e.Name)'" set InitialSize=16384,MaximumSize=32768
    }
} else {
    wmic pagefileset create name="C:\pagefile.sys"
    wmic pagefileset where "name='C:\pagefile.sys'" set InitialSize=16384,MaximumSize=32768
}

Write-Output ""
Write-Output "=== After (settings) ==="
Get-CimInstance Win32_PageFileSetting -ErrorAction SilentlyContinue |
    Select-Object Name, InitialSize, MaximumSize | Format-List
Write-Output "=== After (usage, takes effect now for growth) ==="
Get-CimInstance Win32_PageFileUsage -ErrorAction SilentlyContinue |
    Select-Object Name, AllocatedBaseSize | Format-List
$os = Get-CimInstance Win32_OperatingSystem
Write-Output ("Commit limit = " + [math]::Round($os.TotalVirtualMemorySize/1024) + " MB")
