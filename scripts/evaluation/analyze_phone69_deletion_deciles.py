#!/usr/bin/env python3
"""Reconstruct Phone69 substitution, deletion and insertion counts on frozen test-clean deciles."""

import argparse
import csv
import json
import math
from pathlib import Path

from analyze_phone69_speech_rate_groups import ROOT, read_csv, sha


FROZEN = ROOT / 'artifacts/research/phone69_retained_rate_groups_20261122'
DEFAULT_OUT = ROOT / 'artifacts/research/phone69_deletion_deciles_20261129'
FINAL = (
    ('S4_D264', 'Stride 4 / D264', 'phone69_stride4_dim264_final_local_cpu_20261129',
     'stride4_dim264', 'val-none-epoch=18-step=43700.ckpt'),
    ('S4_D432', 'Stride 4 / D432', 'phone69_stride4_dim432_recheck_local_cpu_20261129',
     'stride4_dim432', 'val-none-epoch=14-step=34900.ckpt'),
    ('P_MEL_L2', 'Mel+L2', 'phone69_mel_layer2_final_local_cpu_20261129',
     'mel_layer2', 'val-none-epoch=49-step=89625.ckpt'),
)
PAIRS = (('E06', 'S4_D432'), ('P_MEL_L3', 'E01'), ('E05', 'S4_D264'),
         ('P_L1', 'S4_D264'), ('E10', 'E05'))
DECILES = [f'decile_{index:02d}' for index in range(1, 11)]
D1, D10 = DECILES[0], DECILES[-1]
FIELDS = ['model', 'name', 'primary', 'checkpoint', 'group', 'utterances', 'reference_phones',
          'phone_errors', 'substitutions', 'deletions', 'insertions', 'per_percent',
          'substitution_percent', 'deletion_percent', 'insertion_percent']


def edit_counts(reference, hypothesis, expected):
    """Return unit-cost S/D/I with diagonal, deletion, insertion traceback priority.

    Every edit path costing at most ``expected`` stays within that distance of
    the main diagonal. Keeping this band therefore preserves all optima when
    the archived distance is correct, while the computed cost checks the archive.
    """
    width = len(hypothesis)
    if expected < abs(len(reference) - width):
        raise ValueError('Archived distance is smaller than the length difference')
    if expected == 0:
        if reference != hypothesis:
            raise ValueError('Archived distance is zero for different phone sequences')
        return 0, 0, 0

    too_costly = expected + 1
    previous = [min(j, too_costly) for j in range(width + 1)]
    trace = []
    for i, ref in enumerate(reference, 1):
        start = max(1, i - expected)
        stop = min(width, i + expected)
        current = [too_costly] * (width + 1)
        current[0] = min(i, too_costly)
        operations = bytearray()
        for j in range(start, stop + 1):
            mismatch = ref != hypothesis[j - 1]
            diagonal = previous[j - 1] + mismatch
            deletion = previous[j] + 1
            insertion = current[j - 1] + 1
            if diagonal <= deletion and diagonal <= insertion:
                current[j] = diagonal
                operations.append(1 if mismatch else 0)
            elif deletion <= insertion:
                current[j] = deletion
                operations.append(2)
            else:
                current[j] = insertion
                operations.append(3)
        trace.append((start, operations))
        previous = current
    if previous[-1] != expected:
        raise ValueError(f'Reconstructed distance {previous[-1]} differs from archived {expected}')

    i, j = len(reference), width
    substitutions = deletions = insertions = 0
    while i and j:
        start, operations = trace[i - 1]
        operation = operations[j - start]
        substitutions += operation == 1
        deletions += operation == 2
        insertions += operation == 3
        i -= operation != 3
        j -= operation != 2
    deletions += i
    insertions += j
    if substitutions + deletions + insertions != expected:
        raise ValueError('Traceback edit count differs from the reconstructed distance')
    return substitutions, deletions, insertions


def latest_models(frozen, record_hash):
    roster = {entry['id']: entry for entry in frozen['models']}
    snapshot = roster['P_MEL_L2']
    roster['P_MEL_L2_SNAPSHOT'] = dict(snapshot, id='P_MEL_L2_SNAPSHOT', is_primary=False)
    for model_id, label, archive, folder, checkpoint in FINAL:
        archive_path = ROOT / 'artifacts/evaluations' / archive
        verification_path = archive_path / 'verification.json'
        verification = json.loads(verification_path.read_text())
        checked, = (entry for entry in verification['models'] if entry['name'] == folder)
        attempt = archive_path / folder / checked.get('attempt', 'attempt_01')
        result_path = attempt / 'result.json'
        result = json.loads(result_path.read_text())
        model = result['model']
        if not (
            verification['complete'] and result['verified_full_corpus']
            and checked['independent_edit_distance_checked'] == result['utterances'] == 2620
            and checked['reference_phones'] == result['reference_phones'] == 189023
            and checked['phone_errors'] == result['phone_errors']
            and checked['csv_sha256'] == result['csv_sha256']
            and checked['checkpoint_sha256'] == model['checkpoint_sha256']
            and Path(model['checkpoint']).name == checkpoint
        ):
            raise ValueError(f'{model_id}: final evaluation does not match verified archive')
        if model_id == 'S4_D432':
            prior = json.loads((ROOT / roster[model_id]['result_json']).read_text())
            if prior['csv_sha256'] != result['csv_sha256']:
                raise ValueError('The two archived evaluations of the selected D432 checkpoint differ')
        record_hash(verification_path)
        roster[model_id] = dict(id=model_id, name=label, is_primary=True, checkpoint=checkpoint,
                                checkpoint_sha256=model['checkpoint_sha256'],
                                result_json=str(result_path.relative_to(ROOT)),
                                predictions_csv=str((attempt / 'utterances.csv').relative_to(ROOT)))
    d264 = roster.pop('S4_D264')
    entries = list(roster.values())
    entries.insert(2, d264)  # Present D264 between the existing D256 and D432 controls.
    return entries


def summarize(entry, group, uids, rows, identified):
    phone_errors = sum(int(rows[uid]['phone_errors']) for uid in uids)
    phones = sum(int(rows[uid]['reference_phones']) for uid in uids)
    sub, delete, insert = (sum(values) for values in zip(*(identified[uid] for uid in uids)))
    if sub + delete + insert != phone_errors:
        raise ValueError(f"{entry['id']}/{group}: group edits do not reproduce archived phone errors")
    return dict(model=entry['id'], name=entry['name'], primary=entry['is_primary'],
                checkpoint=entry['checkpoint'], group=group, utterances=len(uids),
                reference_phones=phones, phone_errors=phone_errors, substitutions=sub,
                deletions=delete, insertions=insert, per_percent=100 * phone_errors / phones,
                substitution_percent=100 * sub / phones, deletion_percent=100 * delete / phones,
                insertion_percent=100 * insert / phones)


def report(entries, grouping, models):
    lines = [
        '# Phone69 test-clean 自然语速十档删除错误率', '',
        '冻结 test-clean 含 2,620 句、40 位说话人、189,023 个参考音素。十档均含 262 句，'
        '按原始每分钟参考音素数排序，录音时长包含停顿。所有模型使用原始语音及相同的档位成员。', '',
        '每档删除率为 **100 × 档内删除数 ÷ 档内参考音素数**。单位代价 Levenshtein 对齐'
        '在回溯的等代价路径中优先匹配或替换，然后删除、插入。逐句校验 S+D+I 等于归档音素错误数，'
        '逐档校验误差合计，并复核完整语料 PER 和检查点、预测 CSV 指纹。', '',
        '本表沿用原有十档配置，加入 Stride 4 / D264，D432 采用同权重复测，Mel+L2 使用训练结束后'
        '的验证最佳检查点。历史中途快照单列。', '',
        '[原始语速分档](../../../speech_rate_analysis/README.md) · '
        '[最终检查点评估](../../evaluations/phone69_final_test_clean_20261129.md) · '
        '[逐档计数与百分比 CSV](groups.csv) · [逐档结果与来源记录](results.json)', '',
        '## 档位构成', '',
        '| 档位 | PPM 范围 | 说话人 | 参考音素 | 音频秒数 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for group, row in grouping.items():
        lines.append(f"| D{int(group[-2:])} | {row['ppm_min']:.2f}–{row['ppm_max']:.2f} | "
                     f"{row['speakers']} | {row['reference_phones']:,} | {row['audio_seconds']:,.3f} |")
    lines.extend(['', '## 删除错误率（%）', '',
                  '| 配置或检查点 | ' + ' | '.join([f'D{i}' for i in range(1, 11)] + ['全量']) + ' |',
                  '| --- | ' + ' | '.join(['---:'] * 11) + ' |'])
    for entry in entries:
        groups = models[entry['id']]
        rates = ' | '.join(f"{groups[group]['deletion_percent']:.3f}" for group in DECILES + ['all'])
        lines.append(f"| {entry['name']} | {rates} |")

    lines.extend(['', '## 重点对照', '',
                  'Δ 为前一个模型减后一个模型。档间对比同时受到自然发音、停顿、句长、文本'
                  '及说话人构成影响。', '',
                  '| 对照 | 全量 Δ 删除率（百分点） | D1 删除率（%） | D10 删除率（%） '
                  '| D10 Δ 删除数 | D10 Δ 替换数 | D10 Δ 插入数 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for first, second in PAIRS:
        a, b = models[first], models[second]
        full = a['all']['deletion_percent'] - b['all']['deletion_percent']
        d1 = f"{a[D1]['deletion_percent']:.3f} / {b[D1]['deletion_percent']:.3f}"
        d10 = f"{a[D10]['deletion_percent']:.3f} / {b[D10]['deletion_percent']:.3f}"
        delta = ' | '.join(f"{a[D10][metric] - b[D10][metric]:+d}"
                           for metric in ('deletions', 'substitutions', 'insertions'))
        lines.append(f"| {a['all']['name']} − {b['all']['name']} | {full:+.3f} | {d1} | {d10} | {delta} |")
    return '\n'.join(lines) + '\n'


def run(out):
    hashes = {}

    def record_hash(path):
        value = sha(path)
        hashes[str(path.relative_to(ROOT))] = value
        return value

    roster_path = FROZEN / 'manifest.json'
    rate_path = FROZEN / 'results.json'
    frozen = json.loads(roster_path.read_text())
    archived_rates = json.loads(rate_path.read_text())
    record_hash(roster_path)
    record_hash(rate_path)
    entries = latest_models(frozen, record_hash)

    buckets, grouping = {}, {}
    for index, group in enumerate(DECILES, 1):
        path = ROOT / frozen['decile_directory'] / f'decile_{index:02d}.txt'
        lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
        uids = [line[0] for line in lines]
        if len(uids) != 262 or len(set(uids)) != 262:
            raise ValueError(f'{group}: expected 262 unique utterances')
        ppm = [float(line[1]) for line in lines]
        buckets[group] = uids
        grouping[group] = dict(ppm_min=min(ppm), ppm_max=max(ppm),
                               speakers=len({uid.split('-')[0] for uid in uids}))
        if record_hash(path) != archived_rates['source_sha256'][str(path.relative_to(ROOT))]:
            raise ValueError(f'{group}: the frozen group file changed')
    all_uids = [uid for bucket in buckets.values() for uid in bucket]
    if len(set(all_uids)) != 2620:
        raise ValueError('Frozen bins must cover the corpus exactly once')
    buckets.update(all=all_uids, slow=all_uids[:786], middle=all_uids[786:1834], fast=all_uids[1834:])

    reference, models = None, {}
    for entry in entries:
        model_id = entry['id']
        predictions = ROOT / entry['predictions_csv']
        result_path = ROOT / entry['result_json']
        source = json.loads(result_path.read_text())
        record_hash(result_path)
        model_source = source.get('model', source)
        if (record_hash(predictions) != source['csv_sha256'] or source['utterances'] != 2620
                or source['reference_phones'] != 189023
                or Path(model_source['checkpoint']).name != entry['checkpoint']
                or model_source['checkpoint_sha256'] != entry['checkpoint_sha256']):
            raise ValueError(f'{model_id}: predictions are not the recorded checkpoint and full corpus')
        records = read_csv(predictions)
        rows = {row['uid']: row for row in records}
        if len(records) != len(rows) or set(rows) != set(all_uids):
            raise ValueError(f'{model_id}: missing or duplicate predictions')
        this_reference = {uid: (row['ref'], int(row['reference_phones']), float(row['audio_seconds']))
                          for uid, row in rows.items()}
        if reference is None:
            reference = this_reference
            for group, metadata in grouping.items():
                metadata['reference_phones'] = sum(reference[uid][1] for uid in buckets[group])
                metadata['audio_seconds'] = math.fsum(reference[uid][2] for uid in buckets[group])
        elif reference != this_reference:
            raise ValueError(f'{model_id}: references, their phone counts or audio durations differ')

        identified = {}
        for uid, row in rows.items():
            ref, hyp = row['ref'].split(), row['hyp'].split()
            if len(ref) != int(row['reference_phones']):
                raise ValueError(f'{model_id}/{uid}: incorrect reference length')
            try:
                identified[uid] = edit_counts(ref, hyp, int(row['phone_errors']))
            except ValueError as error:
                raise ValueError(f'{model_id}/{uid}: {error}') from error
        groups = {group: summarize(entry, group, uids, rows, identified) for group, uids in buckets.items()}
        full = groups['all']
        if (full['phone_errors'] != source['phone_errors']
                or full['reference_phones'] != source['reference_phones']
                or not math.isclose(full['per_percent'] / 100, source['corpus_PER'], rel_tol=1e-12)):
            raise ValueError(f'{model_id}: summary differs from the archived corpus PER')
        archived_id = 'P_MEL_L2' if model_id == 'P_MEL_L2_SNAPSHOT' else model_id
        if model_id not in ('P_MEL_L2', 'S4_D264'):
            archived = archived_rates['models'][archived_id]['groups']
            for group, row in groups.items():
                expected = archived[group]
                if any(row[key] != expected[key] for key in ('utterances', 'reference_phones', 'phone_errors')):
                    raise ValueError(f'{model_id}/{group}: counts differ from the frozen rate aggregate')
        models[model_id] = groups

    out.mkdir(parents=True, exist_ok=True)
    with (out / 'groups.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for groups in models.values():
            writer.writerows(groups[group] for group in ['all', 'slow', 'middle', 'fast'] + DECILES)
    results = dict(schema=1, subset='test-clean', training_hours=460, protocol=frozen['protocol'],
                   alignment='Unit-cost Levenshtein; tie priority match/substitution, deletion, insertion',
                   rate='100 × count / reference phones', utterance_alignments_checked=len(models) * 2620,
                   frozen_groups=grouping,
                   models={entry['id']: dict(entry, predictions_csv_sha256=hashes[entry['predictions_csv']],
                                             groups=models[entry['id']]) for entry in entries},
                   source_sha256=hashes, analysis_script_sha256=sha(__file__))
    (out / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (out / 'REPORT.md').write_text(report(entries, grouping, models), encoding='utf-8')
    print(f'Validated {results["utterance_alignments_checked"]:,} alignments for {len(models)} checkpoints. {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    run(parser.parse_args().out.resolve())
