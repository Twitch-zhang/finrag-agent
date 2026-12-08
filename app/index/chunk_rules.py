"""切片规则：文件类型 → 切法 + 参数。

切法本身写在 chunker 里；这里只管“哪类文件用哪种切法、参数取多少”，规则存在数据库，页面可改。
每次修改版本号加一并记变更记录；入库时把用到的规则和版本写进文档统计，便于查到当时是怎么切的。
"""
from app.db import dumps, loads, now
from app.finance.metadata import DOC_TYPE_LABELS
from app.index.chunker import STRATEGIES as STRATEGY_KEYS

FALLBACK = '*'
FALLBACK_LABEL = '通用规则（未单独配置的类型）'

PARAMS = {
    'child_size': {'label': '检索小段字数', 'type': 'int', 'min': 200, 'max': 1200, 'step': 20, 'common': True,
                   'help': '检索时每一小段大约多少字。小一些找得准，大一些前后文更完整。'},
    'child_overlap': {'label': '相邻小段重叠字数', 'type': 'int', 'min': 0, 'max': 300, 'step': 10,
                      'help': '相邻两段重复多少字，避免一句话被切在两段中间、两边都找不到。'},
    'parent_size': {'label': '回答时附带的上下文字数', 'type': 'int', 'min': 1000, 'max': 8000, 'step': 100,
                    'help': '找到某一小段后，连同它所在章节最多多少字一起交给模型看。'},
    'table_chunk_chars': {'label': '大表每段字数', 'type': 'int', 'min': 600, 'max': 6000, 'step': 100,
                          'help': '表格超过这个字数就按行分成几段，每段都带表头。'},
    'table_row_chunks': {'label': '表格按行另存', 'type': 'bool',
                         'help': '把表格每一行（如“营业收入：2025年 xx；2024年 xx”）单独存一片，问具体数字时更准。'},
    'table_row_max_rows': {'label': '按行另存的表最多行数', 'type': 'int', 'min': 20, 'max': 5000, 'step': 10,
                           'help': '超过这个行数的表不再逐行另存，避免流水类大表产生过多切片。'},
    'whole_max_chars': {'label': '整份存一片的字数上限', 'type': 'int', 'min': 500, 'max': 8000, 'step': 100, 'common': True,
                        'help': '正文总字数不超过它时整份存成一片；超过则改按“自动识别”切。'},
}
_TABLE = ['table_chunk_chars', 'table_row_chunks', 'table_row_max_rows']

STRATEGIES = [
    {'key': 'auto', 'label': '自动识别', 'fit': '大多数文件，拿不准时用它',
     'how': '按标题分章节，普通章节按句子切成小段并保留重叠；章节内出现密集且序号递进的“第X条”条文时，该章节自动改按一条一片切分，不误伤其余章节。',
     'example': '“第三节 管理层讨论与分析”下的正文切成若干约 420 字的小段，每段都带章节名。',
     'params': ['child_size', 'child_overlap', 'parent_size', *_TABLE]},
    {'key': 'section', 'label': '按章节切', 'fit': '年报、招股书、审计报告、法律意见书',
     'how': '按标题分章节，章节内按句子切成小段，相邻小段有少量重叠；不会改成按条切。',
     'example': '“二、主营业务情况”这一节切成 3 段，第 2 段开头重复第 1 段末尾的几十个字。',
     'params': ['child_size', 'child_overlap', 'parent_size', *_TABLE]},
    {'key': 'article', 'label': '按条款切', 'fit': '制度、办法、合同、协议',
     'how': '认出“第十五条”或“3.2”这类条款编号，一条一片；很短的相邻条款合在一起；超长的条款按句切开，续段开头带上条款号。',
     'example': '“第十五条 项目组应……”整条是一片；“3.2 付款方式”整条是一片。',
     'params': ['child_size', 'parent_size', *_TABLE]},
    {'key': 'qa', 'label': '按问答切', 'fit': '访谈记录、问询回复、反馈意见回复',
     'how': '认出“问：”“问题1：”“Q1：”等提问开头，一问连同它的回答放在一片里；回答很长时按句切开，续段开头带上这个问题。',
     'example': '“问：公司前五大客户是谁？答：……”整组是一片，不会把问题和回答拆开。',
     'params': ['child_size', 'parent_size', *_TABLE]},
    {'key': 'whole', 'label': '整份存一片', 'fit': '营业执照、批文、短证明等篇幅很短的材料',
     'how': '正文总字数不超过上限时，整份文件存成一片；超过上限自动改按“自动识别”切。表格仍按表格方式另存。',
     'example': '一页营业执照的全部文字存成一片，问“注册资本多少”时整页一起找到。',
     'params': ['whole_max_chars', 'child_size', 'child_overlap', 'parent_size', *_TABLE]},
]
STRATEGY_MAP = {s['key']: s for s in STRATEGIES}
assert set(STRATEGY_MAP) == set(STRATEGY_KEYS)

DEFAULT_RULES = {
    FALLBACK: ('auto', {}),
    'regulation': ('article', {}),
    'contract': ('article', {'child_size': 600}),
    'interview': ('qa', {'child_size': 600, 'parent_size': 3000}),
    'bank_statement': ('section', {'table_row_max_rows': 2000}),
    'business_license': ('whole', {'whole_max_chars': 3000}),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunk_rules(
  doc_type TEXT PRIMARY KEY, strategy TEXT NOT NULL, params_json TEXT, enabled INTEGER NOT NULL DEFAULT 1,
  version INTEGER NOT NULL DEFAULT 1, note TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS chunk_rule_logs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, doc_type TEXT NOT NULL, action TEXT NOT NULL, version INTEGER,
  before_json TEXT, after_json TEXT, note TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS idx_chunk_rule_logs ON chunk_rule_logs(doc_type, id);
"""


class RuleError(ValueError):
    pass


def type_label(doc_type):
    return FALLBACK_LABEL if doc_type == FALLBACK else DOC_TYPE_LABELS.get(doc_type, doc_type)


def strategy_params(strategy, base, params=None):
    """该切法用到的全部参数：页面给的值优先，没给的取 config.yaml 的默认值。"""
    params = params or {}
    out = {}
    for key in STRATEGY_MAP[strategy]['params']:
        spec = PARAMS[key]
        value = params.get(key, base.get(key))
        if value is None:
            value = 3000 if key == 'whole_max_chars' else spec.get('min')
        out[key] = bool(value) if spec['type'] == 'bool' else int(value)
    return out


def validate(strategy, params, base):
    if strategy not in STRATEGY_MAP:
        raise RuleError(f'不支持的切法：{strategy}')
    allowed = set(STRATEGY_MAP[strategy]['params'])
    extra = [k for k in (params or {}) if k not in allowed]
    if extra:
        raise RuleError(f'“{STRATEGY_MAP[strategy]["label"]}”不使用这些参数：{"、".join(extra)}')
    for key, value in (params or {}).items():
        spec = PARAMS[key]
        if spec['type'] == 'bool':
            if not isinstance(value, bool):
                raise RuleError(f'“{spec["label"]}”只能是开或关')
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
            raise RuleError(f'“{spec["label"]}”要填整数')
        if not spec['min'] <= value <= spec['max']:
            raise RuleError(f'“{spec["label"]}”要在 {spec["min"]}～{spec["max"]} 之间，现在是 {value}')
    full = strategy_params(strategy, base, params)
    if 'child_overlap' in full and full['child_overlap'] * 2 > full['child_size']:
        raise RuleError('“相邻小段重叠字数”不能超过“检索小段字数”的一半')
    if 'child_size' in full and 'parent_size' in full and full['child_size'] > full['parent_size']:
        raise RuleError('“检索小段字数”不能大于“回答时附带的上下文字数”')
    return full


class RuleStore:
    def __init__(self, db, base_cfg):
        self.db = db
        self.base = dict(base_cfg)
        with db.transaction() as conn:
            conn.executescript(SCHEMA)
            if not conn.execute('SELECT 1 FROM chunk_rules LIMIT 1').fetchone():
                for doc_type, (strategy, params) in DEFAULT_RULES.items():
                    full = strategy_params(strategy, self.base, params)
                    conn.execute('INSERT INTO chunk_rules(doc_type, strategy, params_json, enabled, version, note, '
                                 'updated_at) VALUES(?,?,?,1,1,?,?)', (doc_type, strategy, dumps(full), '系统默认', now()))

    # ---- 读取 ----
    def _row(self, doc_type):
        row = self.db.one('SELECT * FROM chunk_rules WHERE doc_type=?', (doc_type,))
        if row:
            row['params'] = loads(row.pop('params_json'), {})
            row['enabled'] = bool(row['enabled'])
        return row

    def all(self):
        rows = self.db.query('SELECT * FROM chunk_rules')
        for row in rows:
            row['params'] = loads(row.pop('params_json'), {})
            row['enabled'] = bool(row['enabled'])
        return {r['doc_type']: r for r in rows}

    def effective(self, doc_type):
        """某类文件实际使用的规则：本类型有启用的规则用本类型的，否则用通用规则。"""
        own = self._row(doc_type or 'other')
        if own and own['enabled'] and own['doc_type'] != FALLBACK:
            return own
        return self._row(FALLBACK)

    def resolve(self, doc_type):
        """入库用：返回 (传给 build_chunks 的配置, 写进文档统计的规则信息)。"""
        rule = self.effective(doc_type)
        cfg = dict(self.base, **rule['params'], strategy=rule['strategy'])
        info = {'rule': rule['doc_type'], 'rule_label': type_label(rule['doc_type']), 'version': rule['version'],
                'strategy': rule['strategy'], 'strategy_label': STRATEGY_MAP[rule['strategy']]['label'],
                'params': rule['params']}
        return cfg, info

    def default_state(self, doc_type):
        """系统默认：有内置规则的类型返回 {strategy, params}；没有的返回 None，表示用通用规则。"""
        if doc_type not in DEFAULT_RULES:
            return None
        strategy, params = DEFAULT_RULES[doc_type]
        return {'strategy': strategy, 'params': strategy_params(strategy, self.base, params)}

    def is_default(self, doc_type, own):
        default = self.default_state(doc_type)
        if default is None:
            return own is None
        return bool(own) and own['enabled'] and own['strategy'] == default['strategy'] and own['params'] == default['params']

    def reset(self, doc_type):
        """恢复系统默认：有内置规则的恢复内置规则，没有的删掉单独规则、改回用通用规则。"""
        default = self.default_state(doc_type)
        if default is None:
            self.remove(doc_type, '恢复系统默认（用通用规则）')
            return None
        return self.save(doc_type, default['strategy'], default['params'], True, '恢复系统默认', action='reset')

    def preview_cfg(self, strategy, params):
        full = validate(strategy, params, self.base)
        return dict(self.base, **full, strategy=strategy)

    # ---- 修改 ----
    @staticmethod
    def _log(conn, doc_type, action, version, before, after, note):
        def snap(r):
            return dumps({'strategy': r['strategy'], 'params': r['params'], 'enabled': r['enabled']}) if r else None
        conn.execute('INSERT INTO chunk_rule_logs(doc_type, action, version, before_json, after_json, note, created_at) '
                     'VALUES(?,?,?,?,?,?,?)', (doc_type, action, version, snap(before), snap(after), note, now()))

    def save(self, doc_type, strategy, params, enabled=True, note='', action=None):
        if doc_type != FALLBACK and doc_type not in DOC_TYPE_LABELS:
            raise RuleError(f'未知的文件类型：{doc_type}')
        full = validate(strategy, params, self.base)
        enabled = True if doc_type == FALLBACK else bool(enabled)
        before = self._row(doc_type)
        if before and before['strategy'] == strategy and before['params'] == full and before['enabled'] == enabled:
            return before
        version = (before['version'] + 1) if before else 1
        after = {'strategy': strategy, 'params': full, 'enabled': enabled}
        with self.db.transaction() as conn:
            conn.execute('INSERT INTO chunk_rules(doc_type, strategy, params_json, enabled, version, note, updated_at) '
                         'VALUES(?,?,?,?,?,?,?) ON CONFLICT(doc_type) DO UPDATE SET strategy=excluded.strategy, '
                         'params_json=excluded.params_json, enabled=excluded.enabled, version=excluded.version, '
                         'note=excluded.note, updated_at=excluded.updated_at',
                         (doc_type, strategy, dumps(full), int(enabled), version, note, now()))
            self._log(conn, doc_type, action or ('update' if before else 'create'), version, before, after, note)
        return self._row(doc_type)

    def remove(self, doc_type, note=''):
        """删掉某类型的单独规则，改回用通用规则。"""
        if doc_type == FALLBACK:
            raise RuleError('通用规则不能删除')
        before = self._row(doc_type)
        if not before:
            return
        with self.db.transaction() as conn:
            conn.execute('DELETE FROM chunk_rules WHERE doc_type=?', (doc_type,))
            self._log(conn, doc_type, 'delete', before['version'], before, None, note)

    def log_counts(self):
        return {r['doc_type']: r['n'] for r in
                self.db.query('SELECT doc_type, COUNT(*) AS n FROM chunk_rule_logs GROUP BY doc_type')}

    def logs(self, limit=200):
        rows = self.db.query('SELECT * FROM chunk_rule_logs ORDER BY id DESC LIMIT ?', (limit,))
        for r in rows:
            r['before'] = loads(r.pop('before_json'), None)
            r['after'] = loads(r.pop('after_json'), None)
            r['doc_type_label'] = type_label(r['doc_type'])
        return rows

    def restore(self, log_id):
        """恢复为某条记录修改后的样子；那次是删除规则，就再删一次（改回用通用规则）。"""
        row = self.db.one('SELECT * FROM chunk_rule_logs WHERE id=?', (log_id,))
        if not row:
            raise RuleError('变更记录不存在')
        after = loads(row['after_json'], None)
        note = f'恢复为 {row["created_at"].replace("T", " ")} 的版本'
        if after is None:
            self.remove(row['doc_type'], note)
            return None
        return self.save(row['doc_type'], after['strategy'], after['params'], after['enabled'], note, action='restore')
