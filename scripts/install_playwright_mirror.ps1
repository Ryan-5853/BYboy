# Playwright Chromium 安装脚本 - 使用国内镜像解决 ECONNRESET 下载失败
#
# 问题：playwright install chromium 从 cdn.playwright.dev 下载时出现 ECONNRESET
# 原因：国内网络访问国际 CDN 不稳定，连接易被重置
#
# 解决：使用 npmmirror 国内镜像下载

$env:PLAYWRIGHT_CHROMIUM_DOWNLOAD_HOST = "https://registry.npmmirror.com/-/binary/chrome-for-testing"
Write-Host "已设置镜像: $env:PLAYWRIGHT_CHROMIUM_DOWNLOAD_HOST" -ForegroundColor Green
Write-Host "正在安装 Chromium..." -ForegroundColor Cyan
& python -m playwright install chromium
