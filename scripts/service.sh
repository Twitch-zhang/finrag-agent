#!/usr/bin/env bash
# 金融文档智能问答（FinRAG）服务管理脚本（macOS / Linux）
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="$ROOT/logs"
LOG_OUT="$LOGDIR/run-app.log"
LOG_ERR="$LOGDIR/run-app.err.log"
PIDFILE="$ROOT/.data/finrag.pid"
DEFAULT_PORT=8105

# 显式 FINRAG_PYTHON 环境变量优先，其次项目 .venv，最后系统 python3。
if [ -n "${FINRAG_PYTHON:-}" ]; then
  PY="$FINRAG_PYTHON"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="$(command -v python3 || true)"
fi
[ -n "${PY:-}" ] || { echo "找不到 Python 解释器，可用 FINRAG_PYTHON=/path/to/python 指定"; exit 2; }

read_env() {
  local key="$1" default="$2" value=""
  if [ -f "$ROOT/.env" ]; then
    value="$(sed -n "s/^${key}=//p" "$ROOT/.env" 2>/dev/null | head -1 | tr -d '\r')"
    # install.sh 可能把值写成带双引号；去掉成对引号，避免引号被当成路径/口令的一部分。
    case "$value" in
      \"*\") value="${value#\"}"; value="${value%\"}" ;;
    esac
  fi
  printf '%s' "${value:-$default}"
}
PORT="$(read_env FINRAG_PORT "$DEFAULT_PORT")"
HOST="$(read_env FINRAG_HOST 127.0.0.1)"
if [ "$HOST" = "0.0.0.0" ]; then HOST=127.0.0.1; fi
HEALTH="http://$HOST:$PORT/api/health"

_is_running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; }

start() {
  if _is_running; then echo "已在运行 (PID $(cat "$PIDFILE"))"; return 0; fi
  rm -f "$PIDFILE"; mkdir -p "$ROOT/.data" "$LOGDIR"
  env -u PYTHONPATH -u PYTHONHOME -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
      -u ALL_PROXY -u all_proxy -u BASH_ENV \
      "$PY" - "$PY" "$ROOT" "$LOG_OUT" "$LOG_ERR" "$PIDFILE" <<'EOF'
import os, sys
py, root, out, err, pidfile = sys.argv[1:6]
pid = os.fork()
if pid == 0:
    os.setsid()
    if os.fork() == 0:
        os.chdir(root)
        with open(pidfile, 'w') as fh:
            fh.write(str(os.getpid()))
        devnull = os.open('/dev/null', os.O_RDWR)
        out_fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        err_fd = os.open(err, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(devnull, 0); os.dup2(out_fd, 1); os.dup2(err_fd, 2)
        # argv[0] 必须是解释器真实路径：venv 里的 python 可能是副本/符号链接，
        # 若传 'python'，CPython 会按 argv[0] 到 PATH 里找解释器，丢失 prefix 与 site-packages。
        os.execv(py, [py, 'app/main.py'])
    os._exit(0)
os.waitpid(pid, 0)
EOF
  for _ in $(seq 1 60); do
    if curl -s --noproxy '*' -o /dev/null --max-time 2 "$HEALTH"; then
      echo "已启动 (PID $(cat "$PIDFILE"))：http://$HOST:$PORT/finrag  日志: logs/run-app.err.log"; return 0
    fi
    _is_running || break
    sleep 0.5
  done
  echo "启动失败，请查看 logs/run-app.err.log" >&2; return 1
}

stop() {
  local pid=""
  if [ -f "$PIDFILE" ]; then pid="$(cat "$PIDFILE" 2>/dev/null || true)"; fi
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    if kill -0 "$pid" 2>/dev/null; then kill -9 "$pid" 2>/dev/null || true; fi
    echo "已停止 (PID $pid)"
  else echo "未运行"; fi
  rm -f "$PIDFILE"
}

status() {
  if _is_running; then
    echo "运行中: PID $(cat "$PIDFILE")（$PY app/main.py）"
    curl -s --noproxy '*' -o /dev/null -w "健康检查: HTTP %{http_code}\n" --max-time 8 "$HEALTH" || true
  else echo "未运行"; fi
}

case "${1:-status}" in
  start) start ;; stop) stop ;; restart) stop; sleep 1; start ;; status) status ;;
  *) echo "用法: $0 start|stop|restart|status"; exit 2 ;;
esac
