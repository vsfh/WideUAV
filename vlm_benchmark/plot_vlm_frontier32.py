"""Audit archived frontier32 outputs and plot them; never runs model inference.

python vlm_benchmark/plot_vlm_frontier32.py --root . --output runs/vlm_frontier32
Requires numpy and matplotlib. Root may also be the original remote repository.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RUNS = [
    ('MiMo-V2.6-Distill-Qwen 9B', 'frontier32_mimo26_distill_qwen9b_p4_20260924', '#c55c32', 'X'),
    ('InternVL3.5 30B-A3B', 'frontier32_internvl35_30b_a3b_p4_20260924', '#3376ae', 's'),
    ('Qwen3-VL 32B', 'frontier32_qwen3vl_32b_p4_20260924_rerun20260924T113800Z', '#af3e68', 'D'),
    ('Qwen3.8 27B', 'frontier32_qwen38_27b_p4_20260924', '#bb7920', 'o'),
    ('Mistral Small3.2 24B', 'frontier32_mistral_small32_24b_p4_20260924', '#557365', '^'),
    ('Gemma 4 31B', 'frontier32_gemma4_31b_p4_20260924_rerun20260924T123648Z', '#7b5da7', 'P'),
]


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def close(a, b):
    assert np.allclose(a, b, rtol=1e-9, atol=1e-9), (a, b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    base = args.root / 'outputs/vlm_benchmark'
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = base / 'manifests/pilot_32query_balanced_20260924.json'
    manifest = read(manifest_path)
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    # Match the archived cluster-bootstrap order exactly; one view per cluster.
    queries = sorted(manifest['queries'], key=lambda q: q['location_id'])
    assert len(queries) == len({q['location_id'] for q in queries}) == 32
    assert len({(q['height'], q['angle']) for q in queries}) == 32
    assert all(len(set(q['candidate_ids'])) == 100 for q in queries)
    assert manifest['protocol']['test_crop_ratio'] == 1.0
    draws = np.random.default_rng(43).integers(0, 32, size=(2000, 32))
    audited, point_rows = [], []
    runtime, prompt = None, None

    def ranks_for(records):
        mapped = {r['query_id']: r for r in records}
        assert len(mapped) == len(records), 'Duplicate terminal queries'
        ordered = [mapped[q['id']] for q in queries]
        ranks = []
        for q, r in zip(queries, ordered):
            assert r['status'] == 'completed'
            assert len(r['ranking']) == 100
            assert set(r['ranking']) == set(q['candidate_ids']) == set(r['scores'])
            expected = sorted(q['candidate_ids'], key=lambda k: -r['scores'][k])
            assert r['ranking'] == expected, (q['id'], 'ranking/score mismatch')
            ranks.append(r['ranking'].index(q['paired_gallery_id']) + 1)
        return ordered, np.array(ranks)

    def metrics_for(ranks):
        return {**{f'exact_r{k}': float(np.mean(ranks <= k)) for k in (1, 5, 10)},
                'exact_mrr': float(np.mean(1 / ranks))}

    for name, dirname, color, marker in RUNS:
        path = base / 'runs' / dirname
        run, summary = read(path / 'run.json'), read(path / 'summary.json')
        meta, protocol = read(path / 'model_metadata.json'), read(path / 'score_protocol.json')
        records, ranks = ranks_for(lines(path / 'results.jsonl'))
        assert len(lines(path / 'results.jsonl')) == 32
        cfg = run['config']
        assert cfg['task'] == 'retrieval' and cfg['parallel'] == 4
        assert cfg['ctx_size'] == 32768 and cfg['cpu_threads'] == 8
        assert cfg['manifest_sha256'] == summary['manifest_sha256'] == manifest_sha
        assert run['hardware']['visible_devices'] == '1'
        assert summary['status'] == 'complete' and not summary['accounting_incomplete']
        assert summary['failed'] == summary['retry_attempts'] == 0
        assert summary['planned'] == summary['completed'] == 32
        assert meta['max_new_tokens'] == protocol['max_new_tokens'] == 1
        assert not meta['prompt_cache'] and not meta['speculative_decoding'] and not meta['do_sample']
        if runtime is None:
            runtime, prompt = cfg['runtime'], meta['prompt']
        assert cfg['runtime'] == runtime and meta['prompt'] == prompt
        http_calls = 0
        for q, r in zip(queries, records):
            assert not r['timing_incomplete'] and r['attempt_count'] == 1
            assert len(r['decisions']) == 100
            assert {d['candidate_id'] for d in r['decisions']} == set(q['candidate_ids'])
            for d in r['decisions']:
                close(d['score'], d['positive_logprob'] - d['negative_logprob'])
                close(d['score'], r['scores'][d['candidate_id']])
                assert d['visual_layout'] == {'query_size': [256, 256], 'candidate_size': [768, 432]}
                http_calls += d['http_requests']
        metrics = metrics_for(ranks)
        for k, v in metrics.items():
            close(v, summary['metrics'][k])
        ci = np.quantile((ranks[draws] <= 1).mean(axis=1), [.025, .975])
        close(ci, summary['ci95']['exact_r1'])
        latencies = np.array([r['online_seconds'] for r in records])
        close(latencies.sum(), summary['gpu_seconds']['online'])
        gpu_hours = float(latencies.mean() / 3.6)
        close(gpu_hours, summary['online_GPU_hours_per_1000'])
        p50, p95 = np.quantile(latencies, [.5, .95])
        close([p50, p95], [summary['online_latency_seconds']['median'], summary['online_latency_seconds']['p95']])
        sessions = lines(path / 'sessions.jsonl')
        starts = {s['session_id'] for s in sessions if s['event'] == 'start'}
        ends = [s for s in sessions if s['event'] == 'end']
        assert len(starts) == len(ends) == 1 and starts == {s['session_id'] for s in ends}
        close(sum(s['elapsed_seconds'] for s in ends), summary['gpu_seconds']['total_occupied'])
        row = dict(name=name, run=dirname, repo_id=cfg['model_lock']['repo_id'],
                   revision=cfg['model_lock']['resolved_commit_sha'], precision=summary['precision'],
                   correct_at_1=int((ranks <= 1).sum()), queries=32, **metrics,
                   ci95_exact_r1=ci.tolist(), online_gpu_hours_per_1000=gpu_hours,
                   median_seconds=float(p50), p95_seconds=float(p95),
                   peak_process_vram_gib=summary['memory']['peak_process_bytes'] / 2**30,
                   full_run_gpu_hours=summary['full_run_GPU_hours'],
                   http_calls=http_calls, extra_logprob_requests=http_calls - 3200,
                   failed_queries=0, query_retry_attempts=0,
                   color=color, marker=marker, latencies=latencies.tolist())
        audited.append(row)
        point_rows += [dict(model=name, query_id=q['id'], location=q['location_id'],
                            altitude=q['height'], heading=q['angle'], exact_rank=int(rank),
                            online_seconds=float(latency))
                       for q, rank, latency in zip(queries, ranks, latencies)]

    baseline_path = base / 'runs/unisag_fp32_pilot32'
    baseline_summary = read(baseline_path / 'balanced32_subset_accuracy.json')
    assert baseline_summary['manifest_sha256'] == manifest_sha
    _, baseline_ranks = ranks_for(lines(baseline_path / 'results.jsonl'))
    baseline = metrics_for(baseline_ranks)
    for k, v in baseline.items():
        close(v, baseline_summary['metrics'][k])
    baseline['correct_at_1'] = int((baseline_ranks <= 1).sum())
    baseline['ci95_exact_r1'] = np.quantile((baseline_ranks[draws] <= 1).mean(axis=1), [.025, .975]).tolist()
    baseline['cost_comparable'] = False
    baseline['note'] = baseline_summary['note']
    frontier = [r for r in audited if not any(
        s['online_gpu_hours_per_1000'] <= r['online_gpu_hours_per_1000'] and s['exact_r1'] >= r['exact_r1']
        and (s['online_gpu_hours_per_1000'] < r['online_gpu_hours_per_1000'] or s['exact_r1'] > r['exact_r1'])
        for s in audited)]
    payload = dict(manifest_sha256=manifest_sha, bootstrap_replicates=2000, bootstrap_seed=43,
                   models=audited, baseline=baseline, observed_frontier=[r['name'] for r in frontier],
                   prompt=prompt, runtime=runtime,
                   notes=['One completed run/model; no inference executed by this script.',
                          'Online GPU occupancy is wall time, not integrated GPU utilization or dollars.',
                          'Parallel pair-level durations must not be summed to estimate query latency.',
                          'Gemma has two additional logprob requests, despite zero query-level retries.',
                          'Model-dependent token counters are not a common visual-token cost measure.'])
    (out / 'audited_metrics.json').write_text(json.dumps(payload, indent=2) + '\n')
    with (out / 'per_query.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(point_rows[0]))
        writer.writeheader(); writer.writerows(point_rows)
    fields = ['name', 'precision', 'correct_at_1', 'exact_r1', 'exact_r5', 'exact_r10', 'exact_mrr',
              'online_gpu_hours_per_1000', 'median_seconds', 'p95_seconds', 'peak_process_vram_gib',
              'full_run_gpu_hours', 'failed_queries', 'extra_logprob_requests']
    with (out / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(audited)
    hashes = {str(p.relative_to(args.root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [manifest_path] + [p for _, d, _, _ in RUNS for p in sorted((base/'runs'/d).glob('*.json*'))]
              + list(baseline_path.glob('*.json*'))}
    (out / 'source_sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': '#26313b', 'text.color': '#26313b',
                         'axes.edgecolor': '#bac2c9', 'xtick.color': '#46515b', 'ytick.color': '#46515b'})
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.2, 7.0), gridspec_kw={'height_ratios': [1.25, 1]})
    fig.subplots_adjust(left=.105, right=.96, top=.94, bottom=.09, hspace=.48)
    ax.set_title('(a) Retrieval accuracy versus online compute', loc='left', fontsize=12, weight='bold', pad=12)
    ax.set(xlim=(5.3, 18.5), ylim=(0, 43), xlabel='Online GPU occupancy (hours per 1,000 queries)',
           ylabel='Exact-pair R@1 (%)')
    ax.set_xticks([6, 8, 10, 12, 14, 16, 18]); ax.set_yticks([0,10,20,30,40])
    ax.grid(axis='both', alpha=.15); ax.set_axisbelow(True)
    offsets = [(10, 14), (10, -17), (10, 14), (10, 14), (10, -18), (-10, 14)]
    for row, offset in zip(audited, offsets):
        x, y = row['online_gpu_hours_per_1000'], row['exact_r1']*100
        ax.scatter(x, y, marker=row['marker'], color=row['color'], edgecolor='white',
                   linewidth=.8, s=78, zorder=4)
        ax.annotate(row['name']+'\n'+f"{y:.2f}%", (x, y), xytext=offset,
                    textcoords='offset points', ha='right' if offset[0] < 0 else 'left', va='center',
                    color=row['color'], fontsize=9, weight='medium')
    bx.set_title('(b) Per-query latency', loc='left', fontsize=12, weight='bold', pad=18)
    rng = np.random.default_rng(43)
    for i, row in enumerate(audited):
        values = np.array(row['latencies'])
        bx.scatter(values, i+rng.uniform(-.13,.13,len(values)), s=14, alpha=.48,
                   color=row['color'], linewidths=0)
        bx.scatter(row['median_seconds'], i, marker='D', s=45, color=row['color'], edgecolor='white', zorder=3)
        bx.text(70, i, f"{row['median_seconds']:.1f}", fontsize=9, va='center', ha='center')
        bx.text(1, i+.32, row['name'], fontsize=8.8, color=row['color'], va='center')
    bx.set(xlim=(0,76), ylim=(len(audited)-.4,-.65), xlabel='Online latency per query (seconds)', yticks=[])
    bx.set_xticks([0,10,20,30,40,50,60]); bx.grid(axis='x', alpha=.18); bx.set_axisbelow(True)
    bx.text(70,-.52,'Median (s)',fontsize=8.5, ha='center')
    bx.legend(handles=[Line2D([0],[0],color='#666',marker='o',linestyle='none',markersize=4,label='One query'),
                       Line2D([0],[0],color='#666',marker='D',linestyle='none',markersize=6,label='Median')],
              loc='lower right', bbox_to_anchor=(1,1.04), borderaxespad=0, ncol=2,
              frameon=False, fontsize=9, columnspacing=1.4, handletextpad=.5)
    for suffix in ('pdf','png'):
        fig.savefig(out/f'vlm_frontier32.{suffix}', dpi=220, facecolor='white', bbox_inches='tight', pad_inches=.08)
    plt.close(fig)
    print(json.dumps({'validated_queries':32*len(audited), 'validated_image_pairs':3200*len(audited),
                      'baseline_queries':32,'frontier':payload['observed_frontier'],'output':str(out)}))


if __name__ == '__main__':
    main()
