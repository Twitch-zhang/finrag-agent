"""在服务器上查看、删除知识库（调用运行中的服务接口，不必打开页面）。

    python scripts/kb_admin.py list
    python scripts/kb_admin.py delete 申报文件 问询文件 处罚文件      # 先列出要删的库并确认
    python scripts/kb_admin.py delete kb_xxx --yes                     # 跳过确认

可写知识库名称或 id。文档多的库由服务在后台清理，命令立即返回；清理进度看 logs/run-app.err.log。
"""
import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.settings import Settings  # noqa: E402


def client():
    s = Settings()
    host = '127.0.0.1' if s.host in ('', '0.0.0.0') else s.host
    base = f'http://{host}:{s.port}'
    headers = {'X-FinRAG-Token': s.access_token} if s.access_token else {}

    def call(method, path):
        req = urllib.request.Request(base + path, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', 'replace')
            raise SystemExit(f'{method} {path} 失败：HTTP {exc.code} {detail[:200]}')
        except urllib.error.URLError as exc:
            raise SystemExit(f'连不上服务 {base}：{exc.reason}。请先 ./scripts/service.sh start')
    return call


def show(kbs):
    print(f'{"id":<24}{"文档":>8}{"解析中":>8}{"对话":>6}  名称')
    for kb in kbs:
        print(f'{kb["id"]:<24}{kb.get("doc_count") or 0:>8}{kb.get("active_count") or 0:>8}'
              f'{kb.get("session_count") or 0:>6}  {kb["name"]}')


def main():
    parser = argparse.ArgumentParser(description='查看、删除知识库')
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('list', help='列出知识库')
    rm = sub.add_parser('delete', help='删除知识库（名称或 id）')
    rm.add_argument('targets', nargs='+')
    rm.add_argument('--yes', action='store_true', help='不再询问确认')
    args = parser.parse_args()

    call = client()
    kbs = call('GET', '/api/kbs')['items']
    if args.cmd == 'list':
        show(kbs)
        return

    picked, missing = [], []
    for target in args.targets:
        hits = [kb for kb in kbs if target in (kb['id'], kb['name'])]
        if len(hits) > 1:
            raise SystemExit(f'名称“{target}”对应多个知识库，请改用 id：' + '、'.join(kb['id'] for kb in hits))
        (picked if hits else missing).extend(hits or [target])
    if missing:
        raise SystemExit('找不到知识库：' + '、'.join(missing) + '。先运行 list 查看名称和 id')
    show(picked)
    if not args.yes and input('以上知识库及其文档、向量、对话将被删除，不可恢复。输入 yes 确认：').strip() != 'yes':
        raise SystemExit('已取消')
    for kb in picked:
        res = call('DELETE', f'/api/kbs/{kb["id"]}')
        tail = '，后台清理中' if res.get('background') else ''
        print(f'已删除 {kb["name"]}（{res.get("deleted_documents") or 0} 个文档{tail}）')


if __name__ == '__main__':
    main()
