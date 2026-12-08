import os
from pathlib import Path
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# 测试不读取本机 .env 与外部模型配置，避免误调真实接口。
# pymilvus 导入时会自动 load_dotenv()，把项目 .env（含访问口令、模型地址）读进环境变量，
# 所以先导入它，再统一清理所有 FINRAG_* / DASHSCOPE_* / MILVUS_* 配置。
import pymilvus  # noqa: E402,F401

for _name in list(os.environ):
    if _name.startswith(('DASHSCOPE_', 'FINRAG_', 'MILVUS_')):
        os.environ.pop(_name)
os.environ['FINRAG_ENV_FILE'] = str(ROOT / 'tests' / '.env.none')
SAMPLES = ROOT / 'samples'


@pytest.fixture(scope='session')
def client(tmp_path_factory):
    """离线模式的完整服务：导入全部样例文档后供接口测试复用。"""
    from fastapi.testclient import TestClient
    from app.api import create_app
    from app.settings import Settings

    settings = Settings(data_dir=tmp_path_factory.mktemp('finrag'))
    settings.offline = True
    with TestClient(create_app(settings)) as c:
        files = [('files', (p.name, p.read_bytes())) for p in sorted(SAMPLES.iterdir())
                 if p.suffix in ('.pdf', '.docx', '.xlsx', '.png')]
        assert c.post('/api/documents', files=files).status_code == 200
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            docs = c.get('/api/documents').json()['items']
            if all(d['status'] in ('done', 'failed') for d in docs):
                break
            time.sleep(0.5)
        yield c


@pytest.fixture(scope='session')
def docs(client):
    return {d['filename']: d for d in client.get('/api/documents').json()['items']}
