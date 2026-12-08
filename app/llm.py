"""模型访问层：OpenAI 兼容的对话 / 多模态接口，DashScope 向量 / 重排，以及离线替身。

问答模型与多模态模型可以分属不同服务商（各自的地址与 Key）。

离线替身让整条链路在没有 API Key 时仍可运行和测试；效果远不如真实模型。
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import math
import re
import time

import httpx
import numpy as np

log = logging.getLogger('finrag.llm')


class ModelError(RuntimeError):
    pass


class ModelUnavailable(ModelError):
    """未配置模型（离线模式）。"""


# 关闭思考模式的参数：DashScope 认 enable_thinking，DeepSeek 认 thinking.type，
# vLLM / SGLang 部署的 Qwen3 系列认 chat_template_kwargs.enable_thinking（前两个会被它们忽略）。
THINKING_KEYS = ('enable_thinking', 'thinking', 'chat_template_kwargs')
RETRY_STATUS = (429, 500, 502, 503, 504)


def strip_think(text):
    """去掉混在正文里的思考过程（未开启 reasoning parser 的 vLLM 会把 <think>…</think> 放进 content）。"""
    text = text or ''
    if '</think>' in text:
        return text.rsplit('</think>', 1)[1].lstrip()
    if text.lstrip().startswith('<think>'):
        return ''           # 只有思考、没有结束标记：输出被截断在思考阶段
    return text


def http_error(status, text):
    """把网关返回的错误体整理成一句可读的话（优先取 error.message）。"""
    message = (text or '').strip()
    try:
        data = json.loads(message)
        err = data.get('error') if isinstance(data, dict) else None
        message = (err.get('message') if isinstance(err, dict) else err) or data.get('message') or message
    except (ValueError, AttributeError):
        pass
    return ModelError(f'HTTP {status}：{str(message)[:300]}')


def empty_answer_error(reasoning_chars, finish, max_tokens):
    """模型没有给出正文时的说明，便于定位是思考模式没关掉还是输出被截断。"""
    if reasoning_chars:
        tail = f'，输出长度上限（max_tokens={max_tokens}）已被思考过程用完' if finish == 'length' else ''
        return ModelError(f'模型只输出了思考过程（{reasoning_chars} 字），没有给出回答{tail}。'
                          '请让模型网关关闭思考模式，或调大 config.yaml 的 generate.max_tokens')
    if finish == 'length':
        return ModelError(f'模型输出被截断，没有给出回答（max_tokens={max_tokens}）')
    return ModelError(f'模型返回了空回答（finish_reason={finish or "无"}）')


def extract_json(text):
    """从模型输出中提取第一个完整 JSON 对象/数组（容忍 ```json 包裹和前后说明文字）。"""
    value = (text or '').strip()
    fence = re.match(r'^```[a-zA-Z]*\s*\n(.*?)\n```', value, re.S)
    if fence:
        value = fence.group(1).strip()
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        pass
    start = next((i for i, ch in enumerate(value) if ch in '{['), -1)
    if start < 0:
        raise ValueError('未找到 JSON')
    opening = value[start]
    closing = '}' if opening == '{' else ']'
    depth, quoted, escaped = 0, False, False
    for i in range(start, len(value)):
        ch = value[i]
        if quoted:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == '"':
                quoted = False
            continue
        if ch == '"':
            quoted = True
        elif ch == opening:
            depth += 1
        elif ch == closing:
            depth -= 1
            if depth == 0:
                return json.loads(value[start:i + 1])
    raise ValueError('JSON 未闭合')


class _ThinkFilter:
    """流式过滤正文里的 <think>…</think>：思考部分不输出，只计数。

    只处理出现在开头的思考块（Qwen3 / DeepSeek-R1 的格式）；正文中间偶然出现的标签原样保留。"""
    OPEN, CLOSE = '<think>', '</think>'

    def __init__(self):
        self.buf = ''
        self.state = 'start'        # start → (thinking →) answer
        self.hidden = 0

    def feed(self, text):
        if self.state == 'answer':
            return text
        self.buf += text
        if self.state == 'start':
            head = self.buf.lstrip()
            if not head:
                return ''
            if len(head) < len(self.OPEN) and self.OPEN.startswith(head):
                return ''           # 还不能判断是不是 <think>
            if not head.startswith(self.OPEN):
                self.state, out, self.buf = 'answer', self.buf, ''
                return out
            self.state, self.buf = 'thinking', head[len(self.OPEN):]
        end = self.buf.find(self.CLOSE)
        if end < 0:
            keep = len(self.CLOSE) - 1     # 结束标签可能跨两个分片
            self.hidden += max(0, len(self.buf) - keep)
            self.buf = self.buf[-keep:] if len(self.buf) > keep else self.buf
            return ''
        self.hidden += end
        out = self.buf[end + len(self.CLOSE):].lstrip()
        self.state, self.buf = 'answer', ''
        return out

    def flush(self):
        out = self.buf if self.state == 'start' else ''
        if self.state == 'thinking':
            self.hidden += len(self.buf)
        self.buf = ''
        return out


class LLMClient:
    def __init__(self, settings):
        self.s = settings
        self._client = None

    @property
    def enabled(self):
        """问答模型可用。"""
        return self.s.llm_enabled

    @property
    def vision_enabled(self):
        return self.s.vision_llm_enabled

    @property
    def client(self):
        if self._client is None:
            self._client = httpx.Client(timeout=httpx.Timeout(self.s.llm_timeout, connect=15),
                                        trust_env=False)
        return self._client

    @staticmethod
    def _headers(api_key):
        return {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}

    @staticmethod
    def _drop_thinking(body, detail):
        """服务商不认识关闭思考的参数时，只去掉报错里点名的参数后重试；返回新 body 或 None。"""
        named = [k for k in THINKING_KEYS if k in body and k in detail]
        if not named and 'thinking' in detail:
            named = [k for k in ('enable_thinking', 'thinking') if k in body]
        if not named:
            return None
        log.info('模型接口不接受参数 %s，去掉后重试', '、'.join(named))
        return {k: v for k, v in body.items() if k not in named}

    def _post(self, url, body, api_key=None, retries=3):
        api_key = self.s.api_key if api_key is None else api_key
        if not api_key or self.s.offline:
            raise ModelUnavailable('未配置模型 API Key 或处于离线模式')
        last = None
        for attempt in range(retries):
            try:
                resp = self.client.post(url, headers=self._headers(api_key), json=body)
                retry_body = self._drop_thinking(body, resp.text) if resp.status_code == 400 else None
                if retry_body is not None:
                    body = retry_body
                    continue
                # 百炼偶发把临时网关/限流问题返回为 400 权限错误；仅对这一明确错误码做有限重试。
                temporary_denied = (resp.status_code == 400 and
                                    'AccessDenied.Unpurchased' in resp.text)
                if resp.status_code in RETRY_STATUS or temporary_denied:
                    last = http_error(resp.status_code, resp.text)
                    if attempt + 1 < retries:
                        delay = min(12.0, 1.5 * (2 ** attempt))
                        log.warning('模型请求暂时失败，%.1f 秒后重试（%d/%d）：%s',
                                    delay, attempt + 1, retries - 1, last)
                        time.sleep(delay)
                    continue
                if resp.status_code >= 400:
                    raise http_error(resp.status_code, resp.text)
                return resp.json()
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last = ModelError(f'模型请求失败：{exc}')
                if attempt + 1 < retries:
                    delay = min(12.0, 1.5 * (2 ** attempt))
                    log.warning('模型网络请求失败，%.1f 秒后重试（%d/%d）：%s',
                                delay, attempt + 1, retries - 1, last)
                    time.sleep(delay)
        raise last or ModelError('模型请求失败')

    def _chat_body(self, messages, model=None, temperature=0.1, max_tokens=2048, tools=None,
                   json_mode=False, stream=False, tool_choice=None):
        body = {'model': model or self.s.chat_model, 'messages': messages,
                'temperature': temperature, 'max_tokens': max_tokens, 'stream': stream}
        if self.s.disable_thinking:
            # 三种写法同时发送：各服务商只认自己的那个，其余忽略；明确报错不认的会在重试时去掉
            body['enable_thinking'] = False
            body['thinking'] = {'type': 'disabled'}
            body['chat_template_kwargs'] = {'enable_thinking': False}
        if tools:
            body['tools'] = tools
            if tool_choice:
                body['tool_choice'] = tool_choice
        if json_mode:
            body['response_format'] = {'type': 'json_object'}
        return body

    # ---- 对话 ----
    def chat(self, messages, model=None, temperature=0.1, max_tokens=2048, json_mode=False):
        body = self._chat_body(messages, model, temperature, max_tokens, json_mode=json_mode)
        data = self._post(f'{self.s.base_url}/chat/completions', body)
        try:
            choice = data['choices'][0]
            message = choice['message']
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelError(f'模型返回格式异常：{str(data)[:300]}') from exc
        content = strip_think(message.get('content'))
        if not content.strip():
            reasoning = message.get('reasoning_content') or message.get('reasoning') or ''
            raise empty_answer_error(len(reasoning), choice.get('finish_reason'), max_tokens)
        return content

    def chat_json(self, messages, model=None, max_tokens=1500):
        text = self.chat(messages, model=model, temperature=0, max_tokens=max_tokens, json_mode=True)
        return extract_json(text)

    def chat_stream(self, messages, tools=None, temperature=0.1, max_tokens=2048, model=None, tool_choice=None):
        """流式对话。产出 ('delta', str) / ('tool_calls', list) / ('finish', reason)。

        tool_choice 为 OpenAI 兼容写法；服务商报错不支持时自动去掉后重试，退回模型自行决定是否调用工具。"""
        if not self.enabled:
            raise ModelUnavailable('未配置模型')
        body = self._chat_body(messages, model, temperature, max_tokens, tools=tools, stream=True,
                               tool_choice=tool_choice)
        calls = {}
        finish = None
        reasoning_chars = 0
        emitted = False             # 已向调用方输出过正文：之后出错不能再整体重试
        think = _ThinkFilter()
        attempts, errors = 0, 0
        while True:
            attempts += 1
            try:
                with self.client.stream('POST', f'{self.s.base_url}/chat/completions',
                                        headers=self._headers(self.s.api_key), json=body) as resp:
                    if resp.status_code >= 400:
                        detail = resp.read().decode('utf-8', 'ignore')[:800]
                        if resp.status_code == 400 and 'tool_choice' in body and 'tool_choice' in detail:
                            log.info('模型接口不接受 tool_choice，去掉后重试')
                            body = {k: v for k, v in body.items() if k != 'tool_choice'}
                            continue
                        retry_body = self._drop_thinking(body, detail) if resp.status_code == 400 else None
                        if retry_body is not None and attempts <= len(THINKING_KEYS):
                            body = retry_body
                            continue
                        err = http_error(resp.status_code, detail)
                        if resp.status_code in RETRY_STATUS and errors < 2:
                            errors += 1
                            delay = 1.5 * (2 ** (errors - 1))
                            log.warning('模型流式请求暂时失败，%.1f 秒后重试（%d/2）：%s', delay, errors, err)
                            time.sleep(delay)
                            continue
                        raise err
                    for line in resp.iter_lines():
                        if not line.startswith('data:'):
                            continue
                        payload = line[5:].strip()
                        if payload == '[DONE]':
                            break
                        try:
                            chunk = json.loads(payload)
                        except ValueError:
                            continue
                        if chunk.get('error') and not chunk.get('choices'):
                            # 部分网关在 HTTP 200 的流里返回错误
                            raise http_error(200, json.dumps(chunk, ensure_ascii=False))
                        for choice in chunk.get('choices') or []:
                            delta = choice.get('delta') or {}
                            reasoning_chars += len(delta.get('reasoning_content') or delta.get('reasoning') or '')
                            text = think.feed(delta.get('content') or '')
                            if text:
                                emitted = True
                                yield 'delta', text
                            for tc in delta.get('tool_calls') or []:
                                slot = calls.setdefault(tc.get('index', 0), {
                                    'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                                if tc.get('id'):
                                    slot['id'] = tc['id']
                                fn = tc.get('function') or {}
                                slot['function']['name'] += fn.get('name') or ''
                                slot['function']['arguments'] += fn.get('arguments') or ''
                            if choice.get('finish_reason'):
                                finish = choice['finish_reason']
                break
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if emitted or calls or errors >= 2:
                    raise ModelError(f'模型请求失败：{exc}') from exc
                errors += 1
                log.warning('模型流式请求网络失败，重试（%d/2）：%s', errors, exc)
                time.sleep(1.5 * (2 ** (errors - 1)))
        tail = think.flush()
        if tail:
            emitted = True
            yield 'delta', tail
        if calls:
            yield 'tool_calls', [calls[i] for i in sorted(calls)]
        elif not emitted:
            raise empty_answer_error(reasoning_chars + think.hidden, finish, max_tokens)
        yield 'finish', finish or ('tool_calls' if calls else 'stop')

    # ---- 多模态 ----
    def vision(self, image_bytes, prompt, mime='image/png', max_tokens=1500, json_mode=False,
               require_complete=False):
        """require_complete：输出因长度上限被截断时抛 ModelError（结构化转写不能用半截结果）。"""
        if not self.vision_enabled:
            raise ModelUnavailable('未配置多模态模型')
        b64 = base64.b64encode(image_bytes).decode()
        messages = [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{b64}'}},
            {'type': 'text', 'text': prompt}]}]
        body = self._chat_body(messages, self.s.vision_model, temperature=0.1 if not json_mode else 0,
                               max_tokens=max_tokens, json_mode=json_mode)
        body.pop('stream', None)
        data = self._post(f'{self.s.vision_base_url}/chat/completions', body, api_key=self.s.vision_api_key)
        try:
            choice = data['choices'][0]
            content = strip_think(choice['message'].get('content'))
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelError(f'模型返回格式异常：{str(data)[:300]}') from exc
        if require_complete and choice.get('finish_reason') == 'length':
            raise ModelError('模型输出超过长度上限被截断')
        return content


# ---- 向量 ----
def _embed_dim_error(exc):
    """向量接口拒绝 dimensions 参数（如 Qwen3-Embedding 非 Matryoshka 模型）。"""
    text = str(exc).lower()
    return ('dimensions' in text or 'matryoshka' in text or 'does not support' in text)


class DashScopeEmbedder:
    provider = 'api'

    def __init__(self, settings, llm):
        self.s, self.llm = settings, llm
        self.dim = settings.embed_dim
        self.signature = f'{settings.embed_model}_{self.dim}'
        # 部分 OpenAI 兼容服务不接受 dimensions（Qwen3-Embedding 系列非 Matryoshka，
        # 改维度会报 400）；首次被拒后改用模型原生维度，后续请求不再带该参数。
        self._send_dim = True

    def _body(self, part):
        body = {'model': self.s.embed_model, 'input': part, 'encoding_format': 'float'}
        if self._send_dim:
            body['dimensions'] = self.dim
        return body

    def _request(self, part):
        url = f'{self.s.embed_base_url}/embeddings'
        try:
            return self.llm._post(url, self._body(part), api_key=self.s.embed_api_key)
        except ModelError as exc:
            if self._send_dim and _embed_dim_error(exc):
                log.info('向量接口不接受 dimensions 参数，改用模型原生维度重试')
                self._send_dim = False
                return self.llm._post(url, self._body(part), api_key=self.s.embed_api_key)
            raise

    def _embed_part(self, part):
        part = [(t or ' ')[:6000] for t in part]
        data = self._request(part)
        rows = [r['embedding'] for r in sorted(data['data'], key=lambda d: d['index'])]
        if rows and len(rows[0]) != self.dim:
            raise ModelError(
                f'向量接口返回 {len(rows[0])} 维，与 FINRAG_EMBED_DIM={self.dim} 不一致；'
                f'请把 .env 的 FINRAG_EMBED_DIM 改成 {len(rows[0])} 后重建向量')
        return rows

    def embed(self, texts):
        """按 embed_batch 分批请求，批与批之间最多 embed_concurrency 路并发，结果保持原顺序。"""
        batch = max(1, self.s.embed_batch)
        parts = [texts[i:i + batch] for i in range(0, len(texts), batch)]
        workers = min(max(1, self.s.embed_concurrency), len(parts))
        if workers <= 1:
            rows = [r for part in parts for r in self._embed_part(part)]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                rows = [r for result in pool.map(self._embed_part, parts) for r in result]
        arr = np.asarray(rows, dtype='float32').reshape(len(texts), self.dim)
        return _normalize(arr)

    def embed_query(self, texts):
        return self.embed(texts)


class HashEmbedder:
    """离线替身：字符 1-2 gram 哈希向量。只保证同词同向，不具备语义理解。"""
    provider = 'hash'

    def __init__(self, dim=512):
        self.dim = dim
        self.signature = f'hash_{dim}'

    def _vec(self, text):
        v = np.zeros(self.dim, dtype='float32')
        text = re.sub(r'\s+', '', (text or '').lower())
        grams = list(text) + [text[i:i + 2] for i in range(len(text) - 1)]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest()[:8], 16)
            v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return v

    def embed(self, texts):
        if not texts:
            return np.zeros((0, self.dim), dtype='float32')
        return _normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, texts):
        return self.embed(texts)


def _normalize(arr):
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return arr / norms


# ---- 重排 ----
def _rerank_format_error(exc):
    """重排接口返回 400/422，通常是请求体格式不被接受（例如把 query 放在 input 里）。"""
    text = str(exc).lower()
    return ('http 400' in text or 'http 422' in text or 'invalid_query' in text
            or 'query is empty' in text)


class DashScopeReranker:
    """重排客户端，兼容两种请求格式：

    * DashScope 原生：``{"input": {"query": …, "documents": […]}, "parameters": {…}}``
    * 平铺（Cohere / Jina / vLLM / New API）：``{"query": …, "documents": […], "top_n": n}``

    ``FINRAG_RERANK_STYLE=auto``（默认）先按原生格式请求，遇到 400/422 自动改用平铺格式
    并记住，后续请求不再多打一次。
    """

    name = 'dashscope'

    def __init__(self, settings, llm):
        self.s, self.llm = settings, llm
        style = (getattr(settings, 'rerank_style', 'auto') or 'auto').lower()
        self._style = style if style in ('dashscope', 'openai') else 'auto'

    def _bodies(self, query, docs, top_n):
        n = top_n or len(docs)
        flat = {'model': self.s.rerank_model, 'query': query, 'documents': docs,
                'top_n': n, 'return_documents': False}
        nested = {'model': self.s.rerank_model,
                  'input': {'query': query, 'documents': docs},
                  'parameters': {'return_documents': False, 'top_n': n}}
        if self._style == 'openai':
            return [flat]
        if self._style == 'dashscope':
            return [nested]
        return [nested, flat]

    def rerank(self, query, docs, top_n=None):
        if not docs:
            return []
        docs = [d[:2000] for d in docs]
        bodies = self._bodies(query, docs, top_n)
        last = None
        for index, body in enumerate(bodies):
            try:
                data = self.llm._post(self.s.rerank_url, body, api_key=self.s.rerank_api_key)
            except ModelError as exc:
                last = exc
                if (self._style == 'auto' and index == 0 and len(bodies) > 1
                        and _rerank_format_error(exc)):
                    log.info('重排接口不接受 DashScope 原生格式，改用平铺格式重试')
                    self._style = 'openai'
                    continue
                raise
            if self._style == 'auto':
                self._style = 'dashscope'
            results = (data.get('output') or {}).get('results') or data.get('results') or []
            return [(r['index'], float(r['relevance_score'])) for r in results]
        raise last or ModelError('重排请求失败')


class LexicalReranker:
    """离线替身：查询词覆盖率 + 字符 bigram 重合度。"""
    name = 'lexical'

    def __init__(self, tokenizer):
        self.tokenize = tokenizer

    def rerank(self, query, docs, top_n=None):
        q_terms = set(self.tokenize(query))
        q_bi = {query[i:i + 2] for i in range(len(query) - 1)}
        scored = []
        for i, doc in enumerate(docs):
            d_terms = set(self.tokenize(doc[:3000]))
            cover = len(q_terms & d_terms) / max(1, len(q_terms))
            bi = sum(1 for g in q_bi if g in doc) / max(1, len(q_bi))
            length_penalty = 1 / (1 + math.log1p(max(0, len(doc) - 1500) / 1500))
            scored.append((i, (0.6 * cover + 0.4 * bi) * length_penalty))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_n] if top_n else scored

