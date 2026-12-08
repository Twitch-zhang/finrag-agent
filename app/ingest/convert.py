"""文件类型识别与 LibreOffice 格式转换。"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

PDF = {'.pdf'}
WORD = {'.docx', '.doc', '.wps', '.rtf', '.odt'}
EXCEL = {'.xlsx', '.xlsm', '.xls', '.ods', '.et'}
PPT = {'.pptx', '.ppt', '.odp', '.dps'}
IMAGE = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
TEXT = {'.txt', '.md', '.markdown', '.csv'}
HTML = {'.html', '.htm'}
SUPPORTED = PDF | WORD | EXCEL | PPT | IMAGE | TEXT | HTML

_lock = threading.Lock()


def kind_of(ext):
    ext = ext.lower()
    for name, group in (('pdf', PDF), ('word', WORD), ('excel', EXCEL), ('ppt', PPT),
                        ('image', IMAGE), ('text', TEXT), ('html', HTML)):
        if ext in group:
            return name
    return None


def soffice_available(cmd='soffice'):
    return shutil.which(cmd) is not None


def soffice_convert(src, out_dir, fmt, cmd='soffice', timeout=300):
    """用 LibreOffice 转换格式，返回输出文件路径。使用独立用户配置，避免与桌面版冲突。"""
    if not soffice_available(cmd):
        raise RuntimeError('未安装 LibreOffice（soffice），无法转换该格式')
    src, out_dir = Path(src), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with _lock, tempfile.TemporaryDirectory(prefix='finrag-lo-') as profile:
        proc = subprocess.run(
            [cmd, '--headless', '--norestore', '--nolockcheck', f'-env:UserInstallation=file://{profile}',
             '--convert-to', fmt, '--outdir', str(out_dir), str(src)],
            capture_output=True, timeout=timeout)
    target = out_dir / f'{src.stem}.{fmt.split(":")[0]}'
    if not target.exists():
        detail = (proc.stderr or proc.stdout).decode('utf-8', 'ignore')[-400:]
        raise RuntimeError(f'格式转换失败：{detail}')
    return target
