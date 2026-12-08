"""用本地模拟的模型接口跑通“有模型”链路：向量、重排、扫描页转写、视觉描述、查询理解、流式生成与计算工具调用。

问答、多模态、向量分别挂在不同前缀并校验各自的 Key，确认三类调用走各自配置的服务商。"""
import json
from pathlib import Path
import socket
import threading
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import pytest
import uvicorn

from app.llm import HashEmbedder

SAMPLES = Path(__file__).resolve().parents[1] / 'samples'
ANSWER = ['2025年公司营业收入为', '3,856,742,315.62元（约38.57亿元）[1]，', '经计算同比增长23.60%[1]。']
SCAN_BLOCKS = {'blocks': [
    {'type': 'heading', 'level': 2, 'text': '七、扫描页转写测试', 'bbox': [80, 60, 600, 90]},
    {'type': 'text', 'level': 0, 'text': '本页由多模态模型转写，期末持有交易性金融资产。', 'bbox': [80, 100, 920, 160]},
    {'type': 'table', 'level': 0, 'text': '', 'rows': [['项目', '期末余额'], ['交易性金融资产', '1,234.56']],
     'bbox': [80, 200, 920, 400]}]}


def _auth(req, key):
    assert req.headers.get('authorization') == f'Bearer {key}', f'{req.url.path} 使用了错误的 Key'


def _mock_app(log):
    app = FastAPI()
    hasher = HashEmbedder(256)

    @app.post('/embed/v1/embeddings')
    async def embeddings(req: Request):
        _auth(req, 'embed-key')
        body = await req.json()
        log['embeddings'] += 1
        assert body['dimensions'] == 256 and len(body['input']) <= 10
        vecs = hasher.embed(body['input'])
        return {'data': [{'index': i, 'embedding': v.tolist()} for i, v in enumerate(vecs)]}

    @app.post('/rerank')
    async def rerank(req: Request):
        _auth(req, 'embed-key')
        body = await req.json()
        log['rerank'] += 1
        docs = body['input']['documents']
        q = body['input']['query']
        scores = [len(set(q) & set(d)) / max(1, len(set(q))) for d in docs]
        order = sorted(range(len(docs)), key=lambda i: -scores[i])
        return {'output': {'results': [{'index': i, 'relevance_score': scores[i]} for i in order]}}

    @app.post('/scan/v1/chat/completions')
    async def vision(req: Request):
        _auth(req, 'scan-key')
        body = await req.json()
        assert body['model'] == 'scan-vl' and body['thinking'] == {'type': 'disabled'}
        prompt = body['messages'][-1]['content'][-1]['text']
        if '扫描的金融文档' in prompt:
            log['scan'] += 1
            assert body['response_format'] == {'type': 'json_object'}
            return {'choices': [{'message': {'content': json.dumps(SCAN_BLOCKS, ensure_ascii=False)},
                                 'finish_reason': 'stop'}]}
        log['vision'] += 1
        return {'choices': [{'message': {'content': '柱状图：2023-2025年营业收入分别为25.40亿元、31.20亿元、38.57亿元。'}}]}

    @app.post('/chat/v1/chat/completions')
    async def chat(req: Request):
        _auth(req, 'chat-key')
        body = await req.json()
        assert body['model'] == 'chat-llm' and body['thinking'] == {'type': 'disabled'}
        messages = body['messages']
        last = messages[-1]['content']
        assert isinstance(last, str), '图片请求不应发给问答模型'
        if body.get('response_format'):
            log['json'] += 1
            if '查询' in str(messages) or '问题' in str(messages):
                q = last.split('问题：')[-1][:100] if '问题：' in last else last[-100:]
                return {'choices': [{'message': {'content': json.dumps(
                    {'rewritten': q, 'sub_queries': ['营业收入 2025年 2024年'], 'companies': [], 'years': [2025],
                     'metrics': ['营业收入'], 'intent': 'numeric', 'needs_calc': True}, ensure_ascii=False)}}]}
            return {'choices': [{'message': {'content': '{}'}}]}
        if not body.get('stream'):
            log['chat'] += 1
            return {'choices': [{'message': {'content': '该表列示公司主要会计数据。'}}]}
        log['stream'].append(messages)
        has_tool_result = any(m['role'] == 'tool' for m in messages)

        def chunks():
            if not has_tool_result:
                args = json.dumps({'expression': 'growth(3856742315.62, 3120456789.10)', 'purpose': '营收同比'})
                for i, part in enumerate((args[:20], args[20:])):
                    tc = {'index': 0, 'function': {'arguments': part}}
                    if i == 0:
                        tc.update(id='call_1', type='function', function={'name': 'calculate', 'arguments': part})
                    yield {'choices': [{'delta': {'tool_calls': [tc]}}]}
                yield {'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}]}
            else:
                for text in ANSWER:
                    yield {'choices': [{'delta': {'content': text}}]}
                yield {'choices': [{'delta': {}, 'finish_reason': 'stop'}]}

        def sse():
            for c in chunks():
                yield f'data: {json.dumps(c, ensure_ascii=False)}\n\n'
            yield 'data: [DONE]\n\n'
        return StreamingResponse(sse(), media_type='text/event-stream')

    @app.exception_handler(AssertionError)
    async def failed(_req, exc):
        log['errors'].append(str(exc))
        return JSONResponse({'error': str(exc)}, status_code=400)

    return app


@pytest.fixture(scope='module')
def mock_dashscope():
    log = {'embeddings': 0, 'rerank': 0, 'vision': 0, 'scan': 0, 'json': 0, 'chat': 0, 'stream': [], 'errors': []}
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(_mock_app(log), host='127.0.0.1', port=port, log_level='warning'))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield f'http://127.0.0.1:{port}', log
    server.should_exit = True
    thread.join(5)


def test_model_backed_pipeline(mock_dashscope, tmp_path):
    from fastapi.testclient import TestClient
    from app.api import create_app
    from app.settings import Settings

    url, log = mock_dashscope
    settings = Settings(data_dir=tmp_path, api_key='chat-key', base_url=f'{url}/chat/v1', chat_model='chat-llm',
                        fast_model='chat-llm', vision_api_key='scan-key', vision_base_url=f'{url}/scan/v1',
                        vision_model='scan-vl', embed_api_key='embed-key', embed_base_url=f'{url}/embed/v1',
                        rerank_url=f'{url}/rerank', embed_dim=256, offline=False, vision_enabled=True,
                        embed_provider='api')
    with TestClient(create_app(settings)) as client:
        health = client.get('/api/health').json()
        assert health['llm_enabled'] is True
        assert health['models']['chat'] == 'chat-llm' and health['models']['vision'] == 'scan-vl'
        pdf = SAMPLES / '华信智能_2025年年度报告.pdf'
        doc_id = client.post('/api/documents', files=[('files', (pdf.name, pdf.read_bytes()))]).json()['items'][0]['id']
        client.app.state.ctx.tasks.wait_idle(120)
        doc = client.get(f'/api/documents/{doc_id}').json()
        assert doc['status'] == 'done', doc.get('error')
        assert doc['stats']['embedding'] == 'text-embedding-v4_256'
        assert log['embeddings'] > 0 and log['vision'] >= 2
        assert doc['parser'] == 'pymupdf+vlm' and log['scan'] == len(doc['stats']['scanned_pages']) >= 1

        blocks = client.get(f'/api/documents/{doc_id}/blocks').json()['items']
        assert any('柱状图' in b['text'] for b in blocks if b['type'] == 'image')
        scanned = [b for b in blocks if b['page'] in doc['stats']['scanned_pages']]
        assert any(b['type'] == 'heading' and b['text'] == '七、扫描页转写测试' for b in scanned)
        table = next(b for b in scanned if b['type'] == 'table')
        assert '1,234.56' in table['text'] and table['data']['ocr_by'] == 'vlm'

        with client.stream('POST', '/api/chat', json={'question': '2025年营业收入是多少？同比增长多少？'}) as r:
            events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith('data:')]
    by_type = {}
    for e in events:
        by_type.setdefault(e['type'], []).append(e)
    assert 'error' not in by_type, by_type.get('error')
    tool = by_type['tool'][0]
    assert tool['expression'].startswith('growth(') and tool['result'] == '23.595441'
    answer = ''.join(e['text'] for e in by_type['delta'])
    assert answer == ''.join(ANSWER)
    verify = by_type['verify'][0]['verify']
    assert verify['unverified'] == [] and verify['invalid_citations'] == [] and verify['cited'] == [1]
    assert log['rerank'] > 0 and log['errors'] == []

    first, second = log['stream'][-2], log['stream'][-1]
    assert first[0]['role'] == 'system' and '【参考资料】' in first[-1]['content']
    assert second[-2]['role'] == 'assistant' and second[-2]['tool_calls'][0]['id'] == 'call_1'
    assert second[-1] == {'role': 'tool', 'tool_call_id': 'call_1',
                          'content': json.dumps({'expression': 'growth(3856742315.62, 3120456789.10)',
                                                 'result': '23.595441'}, ensure_ascii=False)}
