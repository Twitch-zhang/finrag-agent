"""问答评测：检索命中率（文档 / 页码）、答案正确率、数字校验通过率与耗时。

用法：
  python scripts/eval.py                       # 进程内评测：临时数据目录导入 samples/ 后逐题提问
  python scripts/eval.py --url http://127.0.0.1:8105 --ingest   # 对运行中的服务评测（先上传样例文档）
  python scripts/eval.py --only rev_2025,q3_revenue --show      # 只跑部分题目并打印答案
默认使用 .env 中的模型配置；加 --offline 强制离线（检索链路仍完整评测）。
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

SAMPLES = ROOT / 'samples'
DOC_EXTS = {'.pdf', '.docx', '.doc', '.xlsx', '.xls', '.pptx', '.ppt', '.png', '.jpg', '.jpeg', '.txt', '.md', '.csv',
            '.html'}


def load_cases(path, only):
    cases = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if only:
        wanted = set(only.split(','))
        cases = [c for c in cases if c['id'] in wanted]
    return cases


class Remote:
    def __init__(self, url, token):
        import httpx
        self.http = httpx.Client(base_url=url.rstrip('/'), timeout=300, trust_env=False,
                                 headers={'X-FinRAG-Token': token} if token else {})

    def get(self, path):
        r = self.http.get(path)
        r.raise_for_status()
        return r.json()

    def post(self, path, **kw):
        r = self.http.post(path, **kw)
        r.raise_for_status()
        return r.json()

    def close(self):
        self.http.close()


class InProcess(Remote):
    def __init__(self, offline):
        from fastapi.testclient import TestClient
        from app.api import create_app
        from app.settings import Settings
        self.tmp = tempfile.TemporaryDirectory(prefix='finrag_eval_')
        settings = Settings(data_dir=Path(self.tmp.name))
        if offline:
            settings.offline = True
        self.client = TestClient(create_app(settings))
        self.client.__enter__()
        self.http = self.client

    def close(self):
        self.client.__exit__(None, None, None)
        self.tmp.cleanup()


def ingest(api, folder):
    files = [p for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in DOC_EXTS]
    handles = [('files', (p.name, p.read_bytes())) for p in files]
    api.post('/api/documents', files=handles)
    started = time.monotonic()
    while True:
        docs = api.get('/api/documents')['items']
        pending = [d for d in docs if d['status'] not in ('done', 'failed', 'cancelled')]
        if not pending:
            break
        if time.monotonic() - started > 1800:
            raise TimeoutError('文档解析超时')
        time.sleep(1)
    for d in docs:
        mark = '✓' if d['status'] == 'done' else '✗'
        print(f'  {mark} {d["filename"]}  {d["status"]}  {d["stats"].get("seconds", "")}s  '
              f'切片 {d["stats"].get("chunks", 0)}  指标 {d["stats"].get("facts", 0)}  {d.get("error") or ""}')
    return time.monotonic() - started


def norm(s):
    return (s or '').replace(' ', '').replace('\u3000', '')


def source_hit(case, sources):
    if not case.get('doc'):
        return None
    pages = set(case.get('pages') or [])
    for rank, s in enumerate(sources, start=1):
        if case['doc'] not in (s.get('filename') or '') and s.get('type') != 'facts':
            continue
        if s.get('type') == 'facts':
            facts = [f for f in s.get('facts') or [] if case['doc'] in (f.get('filename') or '')]
            if facts and (not pages or any(f.get('page') in pages for f in facts) or
                          all(f.get('page') is None for f in facts)):
                return rank
            continue
        if not pages or s.get('page_start') is None:
            return rank
        span = set(range(s['page_start'], (s.get('page_end') or s['page_start']) + 1))
        span |= {loc.get('page') for loc in s.get('locs') or []}
        if span & pages:
            return rank
    return 0


def answer_ok(case, answer):
    text = norm(answer)
    if case.get('all'):
        return all(norm(x) in text for x in case['all'])
    return any(norm(x) in text for x in case.get('any') or [])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--url', help='评测运行中的服务；不填则进程内评测')
    ap.add_argument('--ingest', action='store_true', help='（--url 模式）先上传 samples/ 下的文档')
    ap.add_argument('--cases', default=str(SAMPLES / 'qa.yaml'))
    ap.add_argument('--docs', default=str(SAMPLES))
    ap.add_argument('--only', default='')
    ap.add_argument('--offline', action='store_true', help='进程内模式强制离线')
    ap.add_argument('--show', action='store_true', help='打印每题答案')
    ap.add_argument('--out', default=str(ROOT / 'eval_report.json'))
    args = ap.parse_args()

    cases = load_cases(args.cases, args.only)
    api = Remote(args.url, os.getenv('FINRAG_ACCESS_TOKEN', '')) if args.url else InProcess(args.offline)
    try:
        health = api.get('/api/health')
        llm = health['llm_enabled']
        print(f'模式：{"大模型 " + health["models"]["chat"] if llm else "离线"}；向量库 {health["vector_backend"]}；'
              f'向量 {health["models"]["embedding"]}')
        ingest_seconds = None
        if not args.url or args.ingest:
            print('导入样例文档…')
            ingest_seconds = ingest(api, args.docs)
            print(f'  导入耗时 {ingest_seconds:.1f}s')

        results = []
        for case in cases:
            t0 = time.monotonic()
            out = api.post('/api/ask', json={'question': case['question']})
            seconds = time.monotonic() - t0
            sources = out.get('sources') or []
            hit = source_hit(case, sources)
            judged = llm or not case.get('llm_only')
            ok = answer_ok(case, out.get('answer', '')) if judged else None
            verify = out.get('verify') or {}
            results.append({'id': case['id'], 'question': case['question'], 'hit_rank': hit, 'answer_ok': ok,
                            'unverified': verify.get('unverified', []), 'invalid_citations': verify.get('invalid_citations', []),
                            'seconds': round(seconds, 2), 'answer': out.get('answer', '')})
            mark = {True: '✓', False: '✗', None: '-'}[ok]
            hit_s = '-' if hit is None else (f'@{hit}' if hit else '未命中')
            print(f'  {mark} {case["id"]:<22} 检索 {hit_s:<5} {seconds:5.2f}s  {case["question"]}')
            if args.show or ok is False:
                print('     ' + out.get('answer', '').replace('\n', '\n     ')[:1200])
    finally:
        api.close()

    retrieval = [r for r in results if r['hit_rank'] is not None]
    judged = [r for r in results if r['answer_ok'] is not None]
    times = [r['seconds'] for r in results]
    summary = {
        'mode': 'llm' if llm else 'offline',
        'cases': len(results),
        'retrieval_hit_rate': round(sum(1 for r in retrieval if r['hit_rank']) / max(1, len(retrieval)), 3),
        'retrieval_hit_at_3': round(sum(1 for r in retrieval if r['hit_rank'] and r['hit_rank'] <= 3) / max(1, len(retrieval)), 3),
        'mrr': round(sum(1 / r['hit_rank'] for r in retrieval if r['hit_rank']) / max(1, len(retrieval)), 3),
        'answer_accuracy': round(sum(1 for r in judged if r['answer_ok']) / max(1, len(judged)), 3),
        'answer_judged': len(judged),
        'verify_clean_rate': round(sum(1 for r in results if not r['unverified'] and not r['invalid_citations'])
                                   / max(1, len(results)), 3),
        'latency_avg_s': round(statistics.mean(times), 2) if times else 0,
        'latency_max_s': round(max(times), 2) if times else 0,
        'ingest_seconds': round(ingest_seconds, 1) if ingest_seconds else None,
    }
    print('\n' + json.dumps(summary, ensure_ascii=False, indent=2))
    Path(args.out).write_text(json.dumps({'summary': summary, 'results': results}, ensure_ascii=False, indent=2),
                              encoding='utf-8')
    print(f'详细结果：{args.out}')


if __name__ == '__main__':
    main()
