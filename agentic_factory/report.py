"""Render a portable offline HTML quality report from a completed factory run."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from .factory import atomic_text, read_jsonl


def escape(value) -> str:
    return html.escape(str(value), quote=True)


def render(run_dir: Path, output: Path | None = None) -> Path:
    m = json.loads((run_dir / 'exports/manifest.json').read_text(encoding='utf-8'))
    a = json.loads((run_dir / 'audit.json').read_text(encoding='utf-8'))
    p = json.loads((run_dir / 'profile.json').read_text(encoding='utf-8')) if (run_dir / 'profile.json').exists() else {}
    splits = m['splits']; train=splits['train']; total=sum(x['verified'] for x in splits.values())
    status = '通过' if a['passed'] and p.get('ok', True) else '需要检查'
    rows=''.join(f'<tr><td>{escape(k)}</td><td>{v["verified"]:,}</td><td>{v["tool_calls"]:,}</td><td>{v["rejected"]:,}</td></tr>' for k,v in splits.items())
    bars=''.join(f'<div class="bar-row"><span>{escape(k)}</span><div class="track"><div style="width:{100*n/max(train["families"].values(),default=1):.1f}%"></div></div><strong>{n}</strong></div>' for k,n in sorted(train['families'].items()))
    samples={}
    for rec in read_jsonl(run_dir / 'exports/sft_train.jsonl'):
        family=rec['metadata']['family']; samples.setdefault(family,rec)
        if len(samples)==len(train['families']):break
    details=[]
    for family,rec in sorted(samples.items()):
        body=''
        for msg in rec['messages']:
            text=msg.get('content') or ''
            if msg.get('tool_calls'):
                text += ('\n' if text else '') + json.dumps(msg['tool_calls'],ensure_ascii=False,indent=2)
            body += f'<div class="message"><b>{escape(msg["role"])}</b><pre>{escape(text)}</pre></div>'
        details.append(f'<details><summary>{escape(family)} · {escape(rec["metadata"]["id"])}</summary>{body}</details>')
    token_stats=p.get('sft',{}).get('splits',{}).get('train',{}).get('context_tokens',{})
    tokens=escape(f'{token_stats.get("mean", "N/A")} / {token_stats.get("p95", "N/A")}')
    test_log=run_dir/'tests.log'; tests=test_log.read_text(encoding='utf-8').strip().splitlines()[-4:] if test_log.exists() else []
    quality=f'完整回放 {a["verified_records"]:,} 条 · 审计问题 {len(a["issues"])} 项 · 数据格式错误 {p.get("error_count", "未执行")} 项 · 告警 {p.get("warning_count", "未执行")} 项'
    doc=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Agentic Data Factory · 数据质量报告</title><style>
*{{box-sizing:border-box}}body{{font-family:system-ui,-apple-system,"Microsoft YaHei",sans-serif;margin:0;color:#14253a;background:#eef3f7;line-height:1.55}}main{{max-width:1180px;margin:auto;padding:36px 22px 60px}}header{{background:#14253a;color:white;padding:32px;border-radius:16px;display:flex;align-items:end;justify-content:space-between;gap:20px}}h1{{font-size:28px;margin:0 0 8px;letter-spacing:-.5px}}h2{{margin-top:0;font-size:20px}}p{{margin:6px 0}}.muted{{color:#52677d;font-size:13px}}header .muted{{color:#b9cce0}}.badge{{background:#d9fae7;color:#0d6b3c;padding:8px 18px;font-weight:700;border-radius:25px;white-space:nowrap}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:13px;margin:20px 0}}.card,section{{background:#fff;border:1px solid #dee7ee;border-radius:13px;padding:22px}}.card strong{{display:block;font-size:30px;color:#0c6267;margin-bottom:5px}}section{{margin:16px 0}}.notice{{border-left:5px solid #e6a329;background:#fff8e8}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;border-bottom:1px solid #dee7ee;padding:12px 6px}}th{{color:#52677d;font-size:13px}}.bar-row{{display:grid;grid-template-columns:132px 1fr 34px;gap:9px;align-items:center;font-size:12px;margin:10px 0}}.track{{height:9px;border-radius:8px;background:#e6eef2}}.track div{{height:100%;background:#14868c;border-radius:8px}}details{{border:1px solid #dbe5ea;border-radius:10px;padding:12px;margin:10px 0}}summary{{cursor:pointer;font-size:14px;font-weight:600}}.message{{margin:12px 0;padding:10px;background:#f5f8fa;border-radius:8px}}.message b{{font-size:12px;color:#0c6267;text-transform:uppercase}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;margin:6px 0;font-size:12px;font-family:ui-monospace,monospace}}code{{font-size:12px}}@media(max-width:800px){{.cards{{grid-template-columns:repeat(2,1fr)}}.grid{{grid-template-columns:1fr}}header{{align-items:start;flex-direction:column}}}}
</style></head><body><main><header><div><div class="muted">PLANNING · Agent 数据生产工厂 / V0.1</div><h1>离线训练数据质量报告</h1><p>可重复场景 · 实际模拟工具返回 · 独立回放验证</p></div><span class="badge">审计：{status}</span></header>
<div class="cards"><div class="card"><strong>{total:,}</strong>已验证轨迹</div><div class="card"><strong>{train['verified']:,}</strong>SFT 训练样本</div><div class="card"><strong>{len(train['families'])}</strong>业务能力类别</div><div class="card"><strong>{sum(s['tool_calls'] for s in splits.values()):,}</strong>模拟工具调用</div></div>
<section class="notice"><h2>结论边界</h2><p>此批数据为确定性参考策略产生的原创合成业务数据，并非 ChatGPT 或外部 Teacher 蒸馏数据，不含生产日志。100% 回放通过仅代表样本满足模拟器与验证规则，不代表 Qwen 得分或真实业务成功率。</p></section>
<div class="grid"><section><h2>训练、验证、测试隔离</h2><table><thead><tr><th>Split</th><th>验证成功</th><th>工具调用</th><th>拒绝</th></tr></thead><tbody>{rows}</tbody></table><p class="muted">训练集上下文 tokens 估算均值 / P95: {tokens}；非模型实际计时。</p><p class="muted">{escape(quality)}</p></section><section><h2>训练样本类别分布</h2>{bars}</section></div>
<section><h2>可核查样本</h2><p class="muted">每类展示一条训练轨迹。点击展开真实导出的消息；不会展示 RL 私有状态或答案键。</p>{''.join(details)}</section>
<section><h2>文件交付与复现</h2><p><code>exports/sft_train.jsonl</code> · 训练输入，含 tools/messages</p><p><code>exports/rl_private_train.jsonl</code> · RL 环境私有任务，禁止直传模型</p><p><code>exports/manifest.json</code> · SHA-256、数量、来源</p><p><code>audit.json / profile.json</code> · 回放和格式验证</p><pre>{escape(chr(10).join(tests))}</pre></section></main></body></html>'''
    output=output or run_dir/'quality-report.html'
    atomic_text(output,doc)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--output',type=Path)
    args=p.parse_args(); print(render(args.run_dir,args.output))

if __name__=='__main__':main()
