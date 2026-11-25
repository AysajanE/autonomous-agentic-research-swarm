"""Offline construction oracles over literal plain text; no live model calls."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import string
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/world_facts.py'
FIXTURES = ROOT / 'tests/fixtures/m8_world_facts'
# Importing this lane must not create __pycache__ inside the checkout.
previous_bytecode = sys.dont_write_bytecode
sys.dont_write_bytecode = True
try:
    spec = importlib.util.spec_from_file_location('m8_world_facts', SCRIPT)
    wf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wf)
finally:
    sys.dont_write_bytecode = previous_bytecode


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def json_read(path):
    return json.loads(path.read_text(encoding='utf-8'))


class TriggerConstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = wf.read_triggers(wf.Inputs())

    def stems(self):
        for kind, rule in self.policy['rules'].items():
            for stem in rule['stems']:
                yield kind, stem

    def test_every_pinned_stem_at_start_and_mid_sentence(self):
        for kind, stem in self.stems():
            for sentence in (stem + ' example.', 'We describe ' + stem + ' example.'):
                with self.subTest(kind=kind, stem=stem, sentence=sentence):
                    self.assertIn(kind, wf.trigger_classes(sentence, self.policy))

    def test_every_stem_after_each_ascii_punctuation_and_underscore(self):
        for kind, stem in self.stems():
            for mark in string.punctuation:
                with self.subTest(stem=stem, mark=mark):
                    self.assertIn(kind, wf.trigger_classes('We saw ' + mark + stem + ' example.', self.policy))

    def test_every_multiword_stem_across_soft_line_break(self):
        for kind, stem in self.stems():
            if ' ' in stem:
                with self.subTest(stem=stem):
                    rows = wf.paragraphs('We saw ' + stem.replace(' ', '\n') + ' example.', 'literal.txt')
                    self.assertEqual(len(rows), 1)
                    self.assertIn(kind, wf.trigger_classes(rows[0]['units'][0], self.policy))

    def test_every_stem_with_each_requested_invisible(self):
        for kind, stem in self.stems():
            for invisible in ('\u200b', '\u034f', '\ufe0f'):
                position = 1  # Within the first word, never at a whitespace boundary.
                variant = stem[:position] + invisible + stem[position:]
                with self.subTest(stem=stem, invisible=ord(invisible)):
                    self.assertIn(kind, wf.trigger_classes(variant + ' example.', self.policy))

    def test_every_stem_between_blank_looking_codepoints(self):
        for kind, stem in self.stems():
            for blank in ('\u115f', '\u1160', '\u3164', '\uffa0', '\u2800'):
                with self.subTest(stem=stem, blank=hex(ord(blank))):
                    text = 'was' + blank + stem + blank + 'by'
                    self.assertEqual(wf.match_text(text), 'was ' + stem + ' by')
                    self.assertIn(kind, wf.trigger_classes(text, self.policy))

    def test_every_stem_in_fullwidth_letters(self):
        for kind, stem in self.stems():
            variant = ''.join(chr(ord(c) + 0xFEE0) if '!' <= c <= '~' else c for c in stem)
            with self.subTest(stem=stem):
                self.assertIn(kind, wf.trigger_classes(variant + ' example.', self.policy))

    def test_every_hyphenated_stem_with_every_dash_variant(self):
        dashes = [chr(n) for n in range(0x110000) if unicodedata.category(chr(n)) == 'Pd']
        dashes += ['\u2053', '\u2212']
        for kind, stem in self.stems():
            if '-' in stem:
                for dash in dashes:
                    with self.subTest(stem=stem, dash=ord(dash)):
                        self.assertIn(kind, wf.trigger_classes(stem.replace('-', dash) + ' example.', self.policy))

    def test_preceding_letter_or_digit_cannot_match_that_stem(self):
        # Isolate each stem: e.g. "xhuman subjects" still contains the separately
        # pinned stem "subjects" if policy gains it. That must not weaken this oracle.
        for kind, stem in self.stems():
            isolated = {'rules': {kind: {'stems': [stem], 'identifier_patterns': []}}}
            for prefix in ('x', '7'):
                with self.subTest(stem=stem, prefix=prefix):
                    self.assertEqual(wf.trigger_classes(prefix + stem, isolated), set())

    def test_handwritten_clean_sentences(self):
        for sentence in ('The curve bends smoothly.', 'A small toy economy has two firms.',
                         'We plot the slope.', 'At time 12 the line turns.', 'In 2025 the curve rose.'):
            with self.subTest(sentence=sentence):
                self.assertEqual(wf.trigger_classes(sentence, self.policy), set())

    def test_identifier_only_construction_examples(self):
        examples = {
            'ethics_approval': ['REC-AB12', 'IACUC-AB12', 'NCT01234567'],
            'licence_or_data_agreement': ['CC-BY-4.0', 'DUA-AB12', 'NDA-AB12'],
            'funding': ['R01AB123456', 'R21AB123456', 'U01AB123456', 'P01AB123456', 'K99AB123456'],
            'archive_deposit': ['10.1234/example', 'GSE12345', 'PRJNA12345', 'E-MTAB-1234', 'arXiv: 2601.12345'],
        }
        # Remove stems so these fixtures can only satisfy the identifier alternative.
        identifiers = copy.deepcopy(self.policy)
        for rule in identifiers['rules'].values():
            rule['stems'] = []
        for kind, sentences in examples.items():
            for sentence in sentences:
                with self.subTest(kind=kind, sentence=sentence):
                    self.assertIn(kind, wf.trigger_classes(sentence, identifiers))

    def test_documented_identifier_floor_covers_every_pattern_and_near_miss(self):
        rows = []
        for line in (ROOT / 'docs/world_facts.md').read_text().splitlines():
            if line.startswith('| `'):
                columns = line.strip('| ').split(' | ')
                if len(columns) == 4:
                    rows.append(tuple(column.strip('`') for column in columns))
        pinned = [(kind, pattern) for kind, rule in self.policy['rules'].items()
                  for pattern in rule['identifier_patterns']]
        self.assertCountEqual([(kind, pattern.replace(r'\|', '|'))
                               for kind, pattern, _, _ in rows], pinned)
        for kind, pattern, example, near_miss in rows:
            with self.subTest(kind=kind, pattern=pattern):
                pattern = pattern.replace(r'\|', '|')
                self.assertIsNotNone(re.search(pattern, wf.match_text(example)))
                self.assertIsNone(re.search(pattern, wf.match_text(near_miss)))

    def test_mixed_script_only_trigger_and_word_boundaries(self):
        self.assertEqual(wf.trigger_classes('The c\u0430t sat.', self.policy), {'mixed_script_word'})
        self.assertEqual(wf.trigger_classes('cat_\u043a\u043e\u0442', self.policy), set())
        self.assertEqual(wf.trigger_classes('cat \u043a\u043e\u0442', self.policy), set())
        self.assertEqual(wf.trigger_classes('c\u0301\u0430t', self.policy), {'mixed_script_word'})

    def test_match_text_order_and_pinned_ranges(self):
        self.assertEqual(wf.match_text('  Ｆ\u200bＵ\u034fＮ\ufe0fＤＥＤ\u2212ＢＹ\tX  '), 'funded-by x')
        self.assertEqual(wf.match_text('&#70;und'), '&#70;und')  # Literal characters, no decoding.
        requested = [0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x3164, 0xFFA0]
        requested += list(range(0x180B, 0x1810)) + list(range(0xFE00, 0xFE10))
        requested += list(range(0xE0000, 0xE1000))
        requested += [n for n in range(0x110000) if unicodedata.category(chr(n)) == 'Cf']
        for n in requested:
            with self.subTest(codepoint=hex(n)):
                expected = 'f und' if n in (0x115F, 0x1160, 0x3164, 0xFFA0) else 'fund'
                self.assertEqual(wf.match_text('f' + chr(n) + 'und'), expected)

    def test_unit_split_rule_and_no_abbreviation_handling(self):
        self.assertEqual(list(wf.split_units('Dr. A said "Yes!" (Fine?) Last bit')), ['Dr.', 'A said "Yes!"', '(Fine?)', 'Last bit'])
        self.assertEqual(list(wf.split_units('A.B remains!Next item.')), ['A.B remains!Next item.'])
        self.assertEqual(list(wf.split_units('One.\u201d Two?\u3009 Three!\u00bb')), ['One.\u201d', 'Two?\u3009', 'Three!\u00bb'])


class WorldFactsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        for file in (FIXTURES / 'empirical').iterdir():
            shutil.copy2(file, self.base / file.name)
        self.registry = self.base / 'registry.json'
        self.paper = self.base / 'paper.txt'
        self.headings = self.base / 'headings.json'
        self.sections = self.base / 'sections.json'
        self.sweep = self.base / 'sweep.json'
        self.exemptions = self.base / 'exemptions.json'
        self.statement = json_read(self.registry)['entries'][0]['statement']

    def check(self, **options):
        return wf.check(self.registry, [self.paper], **options)

    def set_paper(self, text):
        self.paper.write_text(text, encoding='utf-8')

    def set_statement(self, text):
        payload = json_read(self.registry)
        payload['entries'][0]['statement'] = text
        write_json(self.registry, payload)
        self.statement = text

    def refresh_sweep(self, sentences=None, files=None):
        payload = json_read(self.sweep)
        files = files or [self.paper]
        payload['manuscripts'] = [{'file': str(f), 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()} for f in files]
        if sentences is not None:
            payload['sentences'] = sentences
        write_json(self.sweep, payload)

    def sweep_row(self, text, paragraph=1, unit=1, kind='funding', file=None):
        return {'file': str(file or self.paper), 'paragraph': paragraph, 'unit_index': unit,
                'unit_sha256': wf.unit_hash(text), 'pattern_class': kind}

    def exemption_for(self, text):
        write_json(self.exemptions, {'schema_version': wf.EXEMPTIONS_VERSION, 'entries': [{
            'unit_sha256': wf.unit_hash(text), 'reason': 'Synthetic mathematical vocabulary.',
            'reviewed_by': 'fictional-reviewer', 'attested_by': 'fictional-owner',
            'attested_at': '2026-11-25T00:00:00Z'}]})

    def assert_refused(self, result, code):
        self.assertEqual(result['overall'], 'fail')
        self.assertIn(code, result['errors'])

    def test_attested_statement_alone_is_covered(self):
        self.set_paper(self.statement)
        result = self.check()
        self.assertEqual(result['counts']['covered'], 1)
        self.assertEqual(result['units'][0]['registry_entry'], 'fictional-empirical')
        self.assertEqual(result['overall'], 'advisory_pass')

    def test_statement_with_same_sentence_rider_is_uncovered(self):
        self.set_paper(self.statement[:-1] + ' and a second imaginary agency agreed.')
        result = self.check()
        self.assertEqual(result['counts']['uncovered'], 1)
        self.assertEqual(result['overall'], 'fail')

    def test_fragment_is_uncovered(self):
        self.set_paper('The synthetic observations were provided under the fictional Example.')
        self.assertEqual(self.check()['counts']['uncovered'], 1)

    def test_two_sentence_statement_requires_consecutive_complete_run(self):
        first, second = 'The fictional sponsor funded us.', 'The fictional committee approved this example.'
        self.set_statement(first + ' ' + second)
        for text, statuses in ((first + ' ' + second, ['covered', 'covered']),
                               (first, ['uncovered']), (second, ['uncovered']),
                               (second + ' ' + first, ['uncovered', 'uncovered']),
                               (first + '\n\n' + second, ['uncovered', 'uncovered']),
                               (first + ' A curve bends. ' + second, ['uncovered', 'uncovered']),
                               (first + ' ' + second[:-1] + ' and more.', ['uncovered', 'uncovered'])):
            with self.subTest(text=text):
                self.set_paper(text)
                self.assertEqual([r['status'] for r in self.check()['units']], statuses)

    def test_second_unattested_sentence_in_same_paragraph_is_uncovered(self):
        self.set_paper(self.statement + ' A fictional sponsor funded us.')
        result = self.check()
        self.assertEqual([r['status'] for r in result['units']], ['covered', 'uncovered'])

    def test_soft_wrapping_does_not_change_coverage(self):
        first, second = 'The fictional sponsor funded us.', 'The fictional committee approved this example.'
        self.set_statement(first + ' ' + second)
        outcomes = []
        for text in (first + ' ' + second, first + '\n' + second,
                     (first + ' ' + second).replace(' ', '\n')):
            self.set_paper(text)
            result = self.check()
            outcomes.append([(r['unit_sha256'], r['status']) for r in result['units']])
        self.assertEqual(outcomes, [outcomes[0]] * 3)

    def test_normalised_equality_retains_punctuation_and_complete_sentences(self):
        self.set_statement('The fictional sponsor funded us.')
        for text, covered in (('THE fictional sponsor f\u200bunded us.', 1),
                              ('The fictional sponsor funded us!', 0),
                              ('The fictional sponsor funded us', 0)):
            with self.subTest(text=text):
                self.set_paper(text)
                self.assertEqual(self.check()['counts']['covered'], covered)

    def test_coverage_does_not_cross_file_boundary(self):
        first, second = 'The fictional sponsor funded us.', 'The fictional committee approved this example.'
        self.set_statement(first + ' ' + second)
        self.set_paper(first)
        extra = self.base / 'extra.txt'
        extra.write_text(second)
        result = wf.check(self.registry, [self.paper, extra])
        self.assertEqual(result['counts']['uncovered'], 2)

    def test_exemption_is_bound_to_exact_normalized_unit_hash(self):
        text = 'Funding rises in the toy economy.'
        self.set_paper(text)
        self.exemption_for(text)
        result = self.check(exemptions=self.exemptions)
        self.assertEqual(result['units'][0]['status'], 'exempted')
        self.assertEqual(result['units'][0]['exemption'], 1)
        self.set_paper(text.replace('rises', 'risen'))
        self.assertEqual(self.check(exemptions=self.exemptions)['counts']['uncovered'], 1)

    def test_unattested_and_duplicate_exemptions_refused(self):
        self.exemption_for(self.statement)
        payload = json_read(self.exemptions)
        original = copy.deepcopy(payload)
        payload['entries'][0]['attested_by'] = ''
        write_json(self.exemptions, payload)
        self.assert_refused(self.check(exemptions=self.exemptions), 'exemption_owner_attestation_required')
        original['entries'] *= 2
        write_json(self.exemptions, original)
        self.assert_refused(self.check(exemptions=self.exemptions), 'invalid_or_duplicate_exemption_hash')

    def test_declared_section_with_attested_statement_passes(self):
        result = self.check(headings=self.headings, sections=self.sections,
                            model_sweep=self.sweep, author_vendor='codex')
        self.assertEqual(result['overall'], 'pass')
        self.assertEqual(result['sections'], 'checked')
        self.assertEqual(result['counts']['in_section'], 1)

    def test_untriggered_sentence_inside_section_requires_coverage(self):
        self.set_paper(self.paper.read_text() + '\nA curve bends smoothly.\n')
        result = self.check(headings=self.headings, sections=self.sections)
        self.assertEqual(result['counts']['uncovered'], 1)
        row = result['units'][-1]
        self.assertEqual(row['classes'], [])
        self.assertTrue(row['in_section'])

    def test_subordinate_heading_does_not_end_declared_section(self):
        self.set_paper(self.paper.read_text() + '\nDetail\n\nA curve bends smoothly.\n\nResults\n\nAnother curve bends.\n')
        headings = json_read(self.headings) + [{'level':3, 'text':'Detail'}, {'level':2, 'text':'Results'}]
        write_json(self.headings, headings)
        result = self.check(headings=self.headings, sections=self.sections)
        self.assertEqual(result['counts']['uncovered'], 1)
        self.assertEqual(result['units'][-1]['paragraph'], 6)

    def test_undeclared_section_word_heading_fails(self):
        self.assert_refused(self.check(headings=self.headings), 'undeclared_world_fact_section')

    def test_heading_missing_not_whole_paragraph_or_out_of_order_fails_closed(self):
        for headings in ([{'level':1, 'text':'Missing'}],
                         [{'level':1, 'text':self.statement[:-1]}],
                         list(reversed(json_read(self.headings)))):
            with self.subTest(headings=headings):
                write_json(self.headings, headings)
                result = self.check(headings=self.headings)
                self.assertEqual(result['overall'], 'fail')
                # A heading absent from the text, in any of these three ways, is "not found".
                self.assertTrue(any(error.startswith('heading_not_found') for error in result['errors']))
                self.assertFalse(any(error.startswith('heading_ambiguous') for error in result['errors']))

    def test_repeated_heading_paragraphs_refuse_instead_of_ending_section_early(self):
        heading = 'Owner factual disclosures'
        clean = heading + '\n\n' + self.statement + '\n\nA curve bends smoothly.\n\nResults'
        write_json(self.headings, [{'level': 1, 'text': heading}, {'level': 1, 'text': 'Results'}])
        for text, ambiguous, count in (
                (heading + '\n\n' + self.statement + '\n\nResults\n\nA curve bends smoothly.\n\nResults', 'Results', 2),
                (heading + '\n\nResults\n\n' + clean, heading, 2)):
            with self.subTest(text=text):
                self.set_paper(text)
                self.refresh_sweep([])
                result = self.check(headings=self.headings, sections=self.sections,
                                    model_sweep=self.sweep, author_vendor='codex')
                self.assert_refused(result, 'heading_ambiguous:heading_sha256=' + wf.unit_hash(ambiguous)
                                    + f':paragraphs={count}:headings=1')
                self.assertNotIn(ambiguous, json.dumps(result))
        self.set_paper(clean)
        self.refresh_sweep([])
        result = self.check(headings=self.headings, sections=self.sections,
                            model_sweep=self.sweep, author_vendor='codex')
        self.assertEqual(result['overall'], 'fail')
        self.assertEqual(result['counts']['uncovered'], 1)
        self.assertEqual(result['units'][-1]['classes'], [])
        self.assertTrue(result['units'][-1]['in_section'])

    def test_equal_repeated_heading_counts_have_unique_in_order_locations(self):
        heading = 'Owner factual disclosures'
        self.set_paper(heading + '\n\n' + self.statement + '\n\nResults\n\n'
                       + heading + '\n\n' + self.statement)
        write_json(self.headings, [{'level': 1, 'text': heading}, {'level': 1, 'text': 'Results'},
                                   {'level': 1, 'text': heading}])
        self.refresh_sweep([])
        result = self.check(headings=self.headings, sections=self.sections,
                            model_sweep=self.sweep, author_vendor='codex')
        self.assertEqual(result['overall'], 'pass')
        self.assertEqual(result['counts']['in_section'], 2)
        # Match-text counts, rather than raw text counts, also reject an extra occurrence.
        self.set_paper(self.paper.read_text() + '\n\n' + heading.upper())
        result = self.check(headings=self.headings, sections=self.sections)
        self.assert_refused(result, 'heading_ambiguous:heading_sha256=' + wf.unit_hash(heading)
                            + ':paragraphs=3:headings=2')

    def test_declared_but_unlisted_heading_fails(self):
        write_json(self.sections, {'schema_version':wf.SECTIONS_VERSION, 'sections':['Missing']})
        self.assert_refused(self.check(headings=self.headings, sections=self.sections),
                            'declared_world_fact_section_not_found')

    def test_triggered_heading_is_not_implicitly_attested(self):
        self.set_paper('Funding\n\n' + self.statement)
        write_json(self.headings, [{'level':1, 'text':'Funding'}])
        write_json(self.sections, {'schema_version':wf.SECTIONS_VERSION, 'sections':['Funding']})
        self.assertEqual(self.check(headings=self.headings, sections=self.sections)['counts']['uncovered'], 1)
        self.exemption_for('Funding')
        self.assertEqual(self.check(headings=self.headings, sections=self.sections,
                                    exemptions=self.exemptions)['counts']['uncovered'], 0)

    def test_without_headings_sections_unchecked_and_at_most_advisory(self):
        result = self.check(model_sweep=self.sweep, author_vendor='codex', sections=self.sections)
        self.assertEqual(result['sections'], 'unchecked')
        self.assertEqual(result['model_sweep'], 'consumed')
        self.assertEqual(result['overall'], 'advisory_pass')
        self.assert_refused(self.check(require_headings=True), 'headings_required')

    def test_missing_changed_or_unattested_registry_evidence_refused(self):
        evidence = self.base / 'evidence.txt'
        original = evidence.read_bytes()
        evidence.write_bytes(original + b'changed')
        self.assert_refused(self.check(), 'registry_evidence_hash_mismatch')
        evidence.unlink()
        self.assert_refused(self.check(), 'input_unreadable')
        evidence.write_bytes(original)
        payload = json_read(self.registry)
        payload['entries'][0]['attested_by'] = ''
        write_json(self.registry, payload)
        self.assert_refused(self.check(), 'registry_owner_attestation_required')

    def test_registry_duplicate_id_bad_timestamp_and_short_statement_refused(self):
        original = json_read(self.registry)
        cases = []
        duplicate = copy.deepcopy(original)
        duplicate['entries'] *= 2
        cases.append((duplicate, 'invalid_or_duplicate_registry_id'))
        timestamp = copy.deepcopy(original)
        timestamp['entries'][0]['attested_at'] = '2026-11-25T00:00:00'
        cases.append((timestamp, 'registry_owner_attestation_required'))
        short = copy.deepcopy(original)
        short['entries'][0]['statement'] = 'Funding'
        cases.append((short, 'registry_statement_too_short'))
        for payload, code in cases:
            with self.subTest(code=code):
                write_json(self.registry, payload)
                self.assert_refused(self.check(), code)

    def test_trigger_bytes_verified_before_other_inputs(self):
        policy_dir = self.base / 'policy'
        shutil.copytree(ROOT / 'contracts/world_facts', policy_dir)
        with (policy_dir / 'triggers.json').open('ab') as stream:
            stream.write(b' ')
        self.registry.write_text('not json')
        result = self.check(triggers_path=policy_dir / 'triggers.json')
        self.assert_refused(result, 'trigger_hash_mismatch')
        self.assertEqual({r['role'] for r in result['inputs']}, {'trigger_manifest', 'triggers'})

    def test_sweep_binds_every_file_and_unchanged_bytes(self):
        extra = self.base / 'extra.txt'
        extra.write_text('A curve bends.')
        self.assert_refused(wf.check(self.registry, [self.paper, extra], model_sweep=self.sweep,
                                    author_vendor='codex'), 'model_sweep_hash_mismatch')
        self.refresh_sweep(files=[self.paper, extra])
        result = wf.check(self.registry, [self.paper, extra], model_sweep=self.sweep, author_vendor='codex')
        self.assertEqual(result['model_sweep'], 'consumed')
        extra.write_text('A curve turns.')
        self.assert_refused(wf.check(self.registry, [self.paper, extra], model_sweep=self.sweep,
                                    author_vendor='codex'), 'model_sweep_hash_mismatch')

    def test_sweep_listed_untriggered_uncovered_unit_fails(self):
        text = 'The fictional institution enrolled our team.'
        self.set_paper(text)
        self.refresh_sweep([self.sweep_row(text, kind='affiliation')])
        result = self.check(model_sweep=self.sweep, author_vendor='codex')
        self.assertEqual(result['counts']['uncovered'], 1)
        self.assertEqual(result['units'][0]['classes'], [])
        self.assertEqual(result['units'][0]['model_classes'], ['affiliation'])
        self.exemption_for(text)
        self.assertEqual(self.check(model_sweep=self.sweep, author_vendor='codex',
                                    exemptions=self.exemptions)['counts']['exempted'], 1)

    def test_sweep_same_vendor_missing_vendor_and_required_absence_refused(self):
        self.assert_refused(self.check(model_sweep=self.sweep, author_vendor=' ＣＬＡＵＤＥ '),
                            'model_sweep_same_vendor')
        self.assert_refused(self.check(model_sweep=self.sweep), 'model_sweep_vendor_required')
        self.assert_refused(self.check(require_model_sweep=True), 'model_sweep_required')

    def test_result_and_schema_record_both_asserted_vendors_even_when_same(self):
        for author, expected in (('codex', 'advisory_pass'), (' ＣＬＡＵＤＥ ', 'fail')):
            with self.subTest(author=author):
                result = self.check(model_sweep=self.sweep, author_vendor=author)
                self.assertEqual(result['overall'], expected)
                self.assertEqual(result['author_vendor'], author)
                self.assertEqual(result['model_sweep_vendor'], json_read(self.sweep)['vendor'])
        absent = self.check(author_vendor='codex')
        self.assertEqual(absent['author_vendor'], 'codex')
        self.assertIsNone(absent['model_sweep_vendor'])
        schema = json_read(ROOT / 'contracts/schemas/world_facts_result_v1.json')
        for field in ('author_vendor', 'model_sweep_vendor'):
            self.assertIn(field, schema['required'])
            self.assertCountEqual(schema['properties'][field]['type'], ['string', 'null'])
        self.assertIn('--author-vendor codex', (ROOT / 'docs/world_facts.md').read_text())

    def test_sweep_membership_and_duplicate_checks(self):
        original = json_read(self.sweep)
        variants = []
        for field, value in [('paragraph', 99), ('unit_index', 99), ('unit_sha256', '0' * 64), ('file', 'other.txt')]:
            payload = copy.deepcopy(original)
            payload['sentences'][0][field] = value
            variants.append((payload, 'model_sweep_unit_not_found'))
        payload = copy.deepcopy(original)
        payload['manuscripts'] *= 2
        variants.append((payload, 'duplicate_model_sweep_manuscript'))
        payload = copy.deepcopy(original)
        payload['sentences'] *= 2
        variants.append((payload, 'duplicate_model_sweep_unit_class'))
        for payload, code in variants:
            with self.subTest(code=code, payload=payload):
                write_json(self.sweep, payload)
                self.assert_refused(self.check(model_sweep=self.sweep, author_vendor='codex'), code)

    def test_multiple_model_classes_do_not_duplicate_unit_row(self):
        payload = json_read(self.sweep)
        row = copy.deepcopy(payload['sentences'][0])
        row['pattern_class'] = 'funding'
        payload['sentences'].append(row)
        write_json(self.sweep, payload)
        result = self.check(model_sweep=self.sweep, author_vendor='codex')
        self.assertEqual(result['counts']['selected'], 1)
        self.assertEqual(len(result['units'][0]['model_classes']), 2)

    def test_positions_and_complete_input_hashes_no_manuscript_text(self):
        result = self.check(headings=self.headings, sections=self.sections,
                            model_sweep=self.sweep, author_vendor='codex')
        row = result['units'][0]
        self.assertEqual((row['paragraph'], row['first_line'], row['unit_index']), (4, 7, 1))
        self.assertEqual({r['role'] for r in result['inputs']},
                         {'registry', 'text', 'trigger_manifest', 'triggers', 'headings', 'sections', 'evidence', 'model_sweep'})
        for item in result['inputs']:
            self.assertEqual(item['sha256'], hashlib.sha256(Path(item['file']).read_bytes()).hexdigest())
        encoded = json.dumps(result)
        self.assertNotIn(self.statement, encoded)
        self.assertNotIn('The curve bends smoothly', encoded)
        self.assertNotIn('sentence', row)
        self.assertNotIn('text', row)
        self.assertEqual(row['unit_sha256'], wf.unit_hash(self.statement))

    def cli(self, *extra, out=None):
        # Redirect any bytecode produced by the interpreter to the test's temp tree.
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        out = out or self.base / f'result-{len(list(self.base.glob("result-*.json")))}.json'
        return subprocess.run([sys.executable, str(SCRIPT), 'check', '--registry', str(self.registry),
                               '--text', str(self.paper), '--out', str(out), *extra],
                              text=True, capture_output=True, env=env, check=False)

    def test_cli_advisory_exit_and_allow_advisory(self):
        for flags, expected in (([], 1), (['--allow-advisory'], 0)):
            with self.subTest(flags=flags):
                output = self.base / f'result-{expected}.json'
                completed = self.cli(*flags, out=output)
                self.assertEqual(completed.returncode, expected, completed.stderr)
                self.assertEqual(json_read(output)['overall'], 'advisory_pass')

    def test_cli_pass_fail_and_plaintext_listing_only_on_stdout(self):
        completed = self.cli('--headings', str(self.headings), '--sections', str(self.sections),
                             '--model-sweep', str(self.sweep), '--author-vendor', 'codex',
                             '--require-headings', '--require-model-sweep')
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.set_paper('The fictional sponsor funded us.')
        output = self.base / 'failed.json'
        completed = self.cli('--allow-advisory', out=output)
        self.assertEqual(completed.returncode, 1)
        self.assertIn('The fictional sponsor funded us.', completed.stdout)
        self.assertNotIn('The fictional sponsor funded us.', output.read_text())

    def test_cli_required_inputs_fail_with_result(self):
        for flag, code in (('--require-headings', 'headings_required'),
                           ('--require-model-sweep', 'model_sweep_required')):
            with self.subTest(flag=flag):
                output = self.base / (code + '.json')
                completed = self.cli(flag, out=output)
                self.assertEqual(completed.returncode, 1)
                self.assert_refused(json_read(output), code)

    def test_unit_hash_helper_cli(self):
        completed = subprocess.run([sys.executable, str(SCRIPT), 'unit-hash', '--text-string', self.statement],
                                   capture_output=True, text=True, check=False,
                                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), hashlib.sha256(self.statement.casefold().encode()).hexdigest())

    def test_output_cannot_overwrite_a_bound_input(self):
        before = self.paper.read_bytes()
        completed = self.cli('--out', str(self.paper))
        self.assertEqual(completed.returncode, 1)
        self.assertIn('output_would_overwrite_input', completed.stdout)
        self.assertEqual(self.paper.read_bytes(), before)

    def test_output_preflight_protects_all_arguments_before_inputs_are_read(self):
        inputs = [self.registry, self.paper, self.headings, self.sections, self.exemptions,
                  self.sweep, wf.TRIGGERS_PATH, wf.TRIGGERS_PATH.with_name('manifest.json')]
        for target in inputs:
            with self.subTest(target=target):
                before = target.read_bytes() if target.exists() else None
                with mock.patch.object(wf, 'check', side_effect=AssertionError('must not read')):
                    argv = ['check', '--registry', str(self.registry), '--text', str(self.paper),
                            '--headings', str(self.headings), '--sections', str(self.sections),
                            '--exemptions', str(self.exemptions), '--model-sweep', str(self.sweep),
                            '--out', str(target)]
                    with mock.patch('builtins.print') as printed:
                        self.assertEqual(wf.main(argv), 1)
                    self.assertIn(mock.call('output_would_overwrite_input'), printed.call_args_list)
                self.assertEqual(target.read_bytes() if target.exists() else None, before)

    def test_output_cannot_overwrite_text_after_early_refusal(self):
        before = self.paper.read_bytes()
        completed = self.cli('--registry', str(self.base / 'missing.json'), out=self.paper)
        self.assertEqual(completed.returncode, 1)
        self.assertIn('output_would_overwrite_input', completed.stdout)
        self.assertEqual(self.paper.read_bytes(), before)
        with mock.patch.object(wf, 'read_triggers', side_effect=wf.Refusal('trigger_hash_mismatch')):
            with mock.patch('builtins.print') as printed:
                code = wf.main(['check', '--registry', str(self.registry), '--text', str(self.paper),
                                '--out', str(self.paper)])
        self.assertEqual(code, 1)
        self.assertIn(mock.call('output_would_overwrite_input'), printed.call_args_list)
        self.assertEqual(self.paper.read_bytes(), before)

    def test_existing_output_refused_and_exclusive_creation_closes_race(self):
        output = self.base / 'existing.json'
        output.write_text('earlier result')
        completed = self.cli('--allow-advisory', out=output)
        self.assertEqual(completed.returncode, 1)
        self.assertIn('out_exists', completed.stdout)
        self.assertEqual(output.read_text(), 'earlier result')
        output.unlink()
        original_check = wf.check

        def raced_check(*args, **options):
            result = original_check(*args, **options)
            output.write_text('concurrent result')
            return result

        with mock.patch.object(wf, 'check', side_effect=raced_check), mock.patch('builtins.print') as printed:
            code = wf.main(['check', '--registry', str(self.registry), '--text', str(self.paper),
                            '--allow-advisory', '--out', str(output)])
        self.assertEqual(code, 1)
        self.assertIn(mock.call('out_exists'), printed.call_args_list)
        self.assertEqual(output.read_text(), 'concurrent result')

    def test_later_output_guard_still_protects_evidence(self):
        evidence = self.base / 'evidence.txt'
        before = evidence.read_bytes()
        # Exercise the later guard independently of the existing-path preflight.
        with mock.patch.object(Path, 'exists', return_value=False), mock.patch('builtins.print') as printed:
            code = wf.main(['check', '--registry', str(self.registry), '--text', str(self.paper),
                            '--out', str(evidence)])
        self.assertEqual(code, 1)
        self.assertIn(mock.call('output_would_overwrite_input'), printed.call_args_list)
        self.assertEqual(evidence.read_bytes(), before)

    def test_malformed_inputs_always_write_named_failing_result(self):
        registry = json_read(self.registry)
        nul_path = copy.deepcopy(registry)
        nul_path['entries'][0]['evidence']['path'] = 'secret\x00path'
        malformed = [json.dumps(nul_path), '[' * 2000 + '0' + ']' * 2000,
                     'secret malformed JSON', json.dumps({'schema_version': wf.FACTS_VERSION,
                                                         'entries': [None]})]
        for index, text in enumerate(malformed):
            with self.subTest(index=index):
                self.registry.write_text(text)
                output = self.base / f'malformed-{index}.json'
                completed = self.cli('--allow-advisory', out=output)
                self.assertEqual(completed.returncode, 1)
                self.assertNotIn('Traceback', completed.stderr)
                result = json_read(output)
                self.assertEqual(result['overall'], 'fail')
                expected = ['internal_error:ValueError', 'internal_error:RecursionError',
                            'invalid_json_input', 'invalid_registry_entry'][index]
                self.assertIn(expected, result['errors'])
                self.assertNotIn('secret', json.dumps(result))

    def test_unexpected_exception_is_class_only_and_writes_failing_result(self):
        output = self.base / 'unexpected.json'
        with mock.patch.object(wf, 'check', side_effect=RuntimeError('secret exception detail')):
            with mock.patch('builtins.print'):
                code = wf.main(['check', '--registry', str(self.registry), '--text', str(self.paper),
                                '--author-vendor', 'codex', '--out', str(output)])
        self.assertEqual(code, 1)
        result = json_read(output)
        self.assert_refused(result, 'internal_error:RuntimeError')
        self.assertEqual(result['author_vendor'], 'codex')
        self.assertNotIn('secret', json.dumps(result))

    def test_invalid_json_and_non_utf8_fail_without_echoing_input(self):
        self.registry.write_text('secret malformed registry')
        result = self.check()
        self.assert_refused(result, 'invalid_json_input')
        self.assertNotIn('secret', json.dumps(result))
        shutil.copy2(FIXTURES / 'empirical/registry.json', self.registry)
        self.paper.write_bytes(b'\xff')
        self.assert_refused(self.check(), 'text_not_utf8')

    def test_no_writes_besides_named_result(self):
        before = {p.relative_to(self.base): p.read_bytes() for p in self.base.rglob('*') if p.is_file()}
        completed = self.cli('--allow-advisory', out=self.base / 'result.json')
        self.assertEqual(completed.returncode, 0)
        after = {p.relative_to(self.base): p.read_bytes() for p in self.base.rglob('*') if p.is_file()}
        after.pop(Path('result.json'))
        self.assertEqual(before, after)

    def test_all_three_synthetic_modes_pass_and_changed_sentence_fails(self):
        for mode in ('empirical', 'modeling', 'hybrid'):
            with self.subTest(mode=mode):
                target = self.base / mode
                shutil.copytree(FIXTURES / mode, target)
                options = {'headings':target / 'headings.json', 'sections':target / 'sections.json',
                           'model_sweep':target / 'sweep.json', 'author_vendor':'codex',
                           'require_headings':True, 'require_model_sweep':True}
                registry, paper = target / 'registry.json', target / 'paper.txt'
                self.assertEqual(wf.check(registry, [paper], **options)['overall'], 'pass')
                paper.write_text(paper.read_text().replace('fictional Example', 'fictional Altered'))
                payload = json_read(target / 'sweep.json')
                payload['manuscripts'][0]['sha256'] = hashlib.sha256(paper.read_bytes()).hexdigest()
                sentence = paper.read_text().splitlines()[-1]
                payload['sentences'][0]['unit_sha256'] = wf.unit_hash(sentence)
                write_json(target / 'sweep.json', payload)
                result = wf.check(registry, [paper], **options)
                self.assertEqual(result['overall'], 'fail')
                self.assertEqual(result['counts']['uncovered'], 1)
                self.assertEqual(result['model_sweep'], 'consumed')


class BoundaryTests(unittest.TestCase):
    def test_module_has_no_markup_or_renderer_handling(self):
        source = SCRIPT.read_text(encoding='utf-8')
        self.assertIsNone(re.search(r'markdown|html|latex|pandoc|manuscript_rows|markup_content|heading_key|front.matter|identifier_tokens|scoped_identifiers|subprocess', source, re.I))
        self.assertIsNone(re.search(r'^from scripts|^import scripts', source, re.M))

    @unittest.skipUnless(shutil.which('pandoc'), 'pandoc is optional')
    def test_optional_renderer_reproducers_arrive_as_triggered_plaintext(self):
        source = '''**Accepted** at Example Venue.

fun<!-- -->ded by Example Agency.

fun[d]{.letter}ed by Example Agency.

[Accepted at Example Venue](https://invalid.example).

Accepted
at Example Venue.

# Funding {.unnumbered}
'''
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'repro.md'
            path.write_text(source)
            completed = subprocess.run(['pandoc', str(path), '-t', 'plain', '--wrap=none'],
                                       capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            paragraphs = wf.paragraphs(completed.stdout, 'rendered.txt')
            self.assertEqual(len(paragraphs), 6)
            policy = wf.read_triggers(wf.Inputs())
            for paragraph, expected in zip(paragraphs, ['submission_or_venue_status', 'funding', 'funding',
                                                       'submission_or_venue_status', 'submission_or_venue_status', 'funding']):
                with self.subTest(paragraph=paragraph['text']):
                    self.assertIn(expected, wf.trigger_classes(paragraph['text'], policy))


if __name__ == '__main__':
    unittest.main()
