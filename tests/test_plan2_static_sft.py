"""CPU gate and assistant-boundary regression tests; fixtures are not training data."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import plan2_static_sft as static


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


SOURCE = {**static.SOURCE_PIN, 'configuration': 'gemma-26b-a4b-calendar',
          'source_method': 'viewer_snapshot_unpinned', 'source_rows_revision_pinned': False}


def fixture(split, serial):
    tid = f'fixture-{serial}'
    return {
        'messages': [
            {'role': 'system', 'content': 'Fixture calendar assistant.'},
            {'role': 'user', 'content': f'Fixture request {serial}.'},
            {'role': 'assistant', 'content': 'Checking now.', 'tool_calls': [
                {'type': 'function', 'id': 'fixture-call', 'function': {
                    'name': 'get_current_datetime', 'arguments': {}}}]},
            {'role': 'tool', 'tool_call_id': 'fixture-call', 'content': 'Fixture observation.'},
            {'role': 'assistant', 'content': 'Fixture answer.'},
            {'role': 'assistant', 'content': 'Fixture followup.'}],
        'tools': [{'type': 'function', 'function': {'name': 'get_current_datetime',
                  'description': 'Fixture date lookup.', 'parameters': {'type': 'object', 'properties': {}}}}],
        'metadata': {'id': tid, 'split': split, 'family': 'date_time_reasoning',
                     'source_repo': SOURCE['repo'], 'source_revision': SOURCE['revision'],
                     'source_license': SOURCE['license'], 'teacher_model': SOURCE['teacher_model'],
                     'source_configuration': SOURCE['configuration'], 'source_method': SOURCE['source_method'],
                     'source_rows_revision_pinned': False, 'source_row_no': serial, 'source_shard': 'fixture-shard',
                     'source_blueprint_id': tid, 'source_record_sha256': digest(tid.encode()),
                     'prompt_group_sha256': digest(f'group-{serial}'.encode()), 'verified': False,
                     'replay_verified': False, 'publisher_decision_summary_model_input': False,
                     'publisher_decision_summary': 'Fixture private metadata excluded by gate.'}}


def bundle(folder, train, holdout):
    entries = {}
    for split, rows in [('train', train), ('holdout', holdout)]:
        path = folder/f'{split}.jsonl'
        raw = ''.join(json.dumps(r)+'\n' for r in rows).encode()
        path.write_bytes(raw)
        entries[split] = {'path': path.name, 'sha256': digest(raw), 'rows': len(rows), 'bytes': len(raw)}
    path = folder/'manifest.json'
    raw = json.dumps({'source': SOURCE, 'source_schema_only': True, 'replay_verified_rows': 0,
                      'allowed_tool_names': sorted(static.ALLOWED_TOOLS), 'files': entries}).encode()
    path.write_bytes(raw)
    return path, digest(raw)


class TestStaticGate(unittest.TestCase):
    def test_hash_binding_nonreplay_and_metadata(self):
        with TemporaryDirectory() as temp:
            manifest, sha = bundle(Path(temp), [fixture('train', 0)], [fixture('holdout', 1)])
            rows, report = static.load_corpus(manifest, sha)
            self.assertFalse(report['source_rows_revision_pinned'])
            self.assertEqual(report['replay_verified_rows'], 0)
            self.assertNotIn('publisher_decision_summary', rows['train'][0]['metadata'])
            with self.assertRaisesRegex(static.GateError, 'manifest content hash'):
                static.load_corpus(manifest, '0'*64)
            path = manifest.parent/'holdout.jsonl'
            path.write_bytes(path.read_bytes()+b'\n')
            with self.assertRaisesRegex(static.GateError, 'corpus hash/size'):
                static.load_corpus(manifest, sha)

    def test_relabelled_and_prompt_overlap(self):
        with TemporaryDirectory() as temp:
            train = fixture('train', 0)
            bad = deepcopy(train)
            bad['metadata']['split'] = 'holdout'
            path, sha = bundle(Path(temp), [train], [bad])
            with self.assertRaisesRegex(static.GateError, 'overlap: id'):
                static.load_corpus(path, sha)
            bad = fixture('holdout', 1)
            bad['messages'][1]['content'] = train['messages'][1]['content'].upper() + '  '
            path, sha = bundle(Path(temp), [train], [bad])
            with self.assertRaisesRegex(static.GateError, 'overlap: visible_user_prompt'):
                static.load_corpus(path, sha)

    def test_false_replay_and_tool_provenance_rejected(self):
        row = fixture('train', 0)
        row['metadata']['replay_verified'] = True
        with self.assertRaisesRegex(static.GateError, 'replay_verified'):
            static.validate_row(row, 'train', SOURCE)
        row = fixture('train', 0)
        row['messages'][3]['tool_call_id'] = 'wrong'
        with self.assertRaisesRegex(static.GateError, 'unmatched'):
            static.validate_row(row, 'train', SOURCE)
        row = fixture('train', 0)
        row['tools'][0]['function']['name'] = 'undeclared_fixture_tool'
        with self.assertRaisesRegex(static.GateError, 'reviewed calendar name set'):
            static.validate_row(row, 'train', SOURCE)

    def test_current_turn_only_target_and_prefix_failure(self):
        row = fixture('train', 0)
        class CharTokenizer:
            def __call__(self, text, **kwargs):
                return {'input_ids': [ord(c) for c in text], 'offset_mapping': [(i,i+1) for i in range(len(text))]}
        def rendered(token, messages, tools, generation=False):
            text = ''.join(m['role']+':'+m['content']+';' for m in messages)
            return text+'assistant:' if generation else text
        tok = CharTokenizer()
        i = 4
        with patch.object(static, 'render', rendered):
            encoded = static.encode_assistant_turn(tok,row,i,10000)
            target = ''.join(chr(t) for t in encoded.labels if t != -100)
            self.assertEqual(target, 'Fixture answer.;')
            self.assertEqual(encoded.assistant_turns, 1)
            self.assertNotIn('Fixture observation', target)
        with patch.object(static, 'render', side_effect=['prefix','bad-prefix']):
            with self.assertRaisesRegex(static.GateError, 'prefix mismatch'):
                static.encode_assistant_turn(tok,row,i,10000)


if __name__=='__main__': unittest.main()
