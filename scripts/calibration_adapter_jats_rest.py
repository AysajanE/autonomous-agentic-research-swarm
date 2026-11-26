#!/usr/bin/env python3.11
"""Configurable JSON listing / JATS adapter. Runtime bytes go only to its recorder."""
from __future__ import annotations

from datetime import date
import json
import re
import sys
import xml.etree.ElementTree as ET
from xml.parsers import expat

import calibration as core

EXCLUSION_REASONS = frozenset()
BLOCKS = frozenset({'title', 'p', 'list-item', 'tr', 'ref', 'disp-formula', 'caption', 'def', 'term'})
DROPS = frozenset({'graphic', 'inline-graphic', 'media', 'object-id'})
ROOT_CHILDREN = frozenset({'front', 'body', 'back', 'floats-group', 'sub-article', 'response'})
PROBE_FACTS = ('listing_fields', 'file_served', 'xml_parse', 'root', 'children', 'article_type',
               'assessment', 'grade_groups', 'reviews', 'licence', 'publication_history', 'decision_date', 'assessment_separate')
require = core.require
Refusal = core.Refusal


def validate_definition(definition):
    require(set(('article_template', 'root', 'article_types', 'sub_article_roles', 'grade_keyword_types',
                 'scales', 'licence', 'manuscript_parts', 'back_sec_types', 'publication_history',
                 'decision_date', 'max_xml_depth')).issubset(definition), 'invalid_jats_definition')
    require(set(definition['manuscript_parts']) <= {'title', 'abstract', 'body', 'app-group', 'ref-list', 'sec'}, 'invalid_parts')
    require(set(definition['grade_keyword_types']) == set(definition['scales']), 'invalid_scales')
    require(all(terms and len(terms) == len(set(terms)) and all(t == t.strip().casefold() for t in terms)
                for terms in definition['scales'].values()), 'invalid_scales')
    require({'assessment', 'review'} <= set(definition['sub_article_roles'].values()), 'invalid_roles')
    require({'template', 'probe_template', 'items_path', 'total_path', 'required_paths'} <= set(definition['listing']), 'invalid_jats_definition')
    require(all(marker.strip() for marker in definition['markers']), 'invalid_markers')
    for kind, names in (('single', ('item_id', 'version', 'published', 'version_date', 'status')),
                        ('list', ('subjects', 'strength_terms', 'significance_terms'))):
        require(all(name in definition['listing_fields'] and definition['listing_fields'][name]['kind'] == kind
                    for name in names), 'invalid_jats_definition')


def validate_plan(definition, plan):
    require(plan['outcome_kind'] == 'graded', 'adapter_outcome_kind')


def request(url, *, definition, allow_network):
    return _http_get(url, definition=definition, allow_network=allow_network)


def _http_get(url, *, definition, allow_network):
    """Sole transport entry point; all network-module references are in this body."""
    import urllib.request
    import urllib.error
    import urllib.parse

    require(allow_network, 'network_not_allowed')
    parsed = urllib.parse.urlsplit(url)
    require(parsed.scheme == 'https' and parsed.hostname in definition['hosts_allowed']
            and parsed.username is None and parsed.password is None and parsed.port is None
            and '@' not in url and not parsed.fragment, 'url_not_allowed')
    require(not any(k in {'token', 'key', 'password', 'secret', 'auth'}
                    for k, _ in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)), 'secret_in_url')

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    maximum = definition['max_response_bytes']
    try:
        opener = urllib.request.build_opener(NoRedirect())
        request = urllib.request.Request(url, method='GET', headers={'User-Agent': definition['user_agent']})
        with opener.open(request, timeout=30) as response:
            payload = response.read(maximum)
            # Conservatively refuse a response that fills the cap, without a
            # further read to distinguish exact-cap EOF from an oversized file.
            failure = 'response_too_large' if len(payload) >= maximum else None
            length = response.headers.get('Content-Length')
            if failure is None and length is not None:
                try:
                    if int(length) != len(payload):
                        failure = 'fetch_failed'
                except ValueError:
                    failure = 'fetch_failed'
            return response.status, payload[:maximum], failure
    except urllib.error.HTTPError as exc:
        # Never follow a Location or accept an error page as an article.
        with exc:
            if exc.code in (403, 429):
                return exc.code, b'', 'source_refused'
            payload = exc.read(maximum)
        return exc.code, payload, 'redirect_refused' if 300 <= exc.code < 400 else 'fetch_failed'
    except (OSError, ValueError):
        return None, b'', 'fetch_failed'


def local(name):
    return name.rsplit('}', 1)[-1]


def children(element, name):
    return [e for e in element if local(e.tag) == name]


def path_elements(element, path):
    nodes = [element]
    for name in path:
        nodes = [child for node in nodes for child in node if local(child.tag) == name]
    return nodes


def text(element):
    return ''.join(element.itertext()).strip()


def nonspace(value):
    return sum(not c.isspace() for c in value)


def parse_xml(payload, definition):
    require(len(payload) <= definition['max_response_bytes'], 'xml_too_large')
    depth = 0
    parser = expat.ParserCreate()

    def start(name, attrs):
        nonlocal depth
        depth += 1
        require(depth <= definition['max_xml_depth'], 'xml_too_deep')

    def end(name):
        nonlocal depth
        depth -= 1

    def entity(*args):
        raise Refusal('xml_entity_declaration')

    def external(context, base, system_id, public_id):
        # A DOCTYPE's external subset is an inert declaration, never fetched.
        # An external general entity reference is forbidden; declarations in the
        # internal subset are already stopped by EntityDeclHandler.
        require(context is None, 'xml_entity_declaration')
        return 1

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.EntityDeclHandler = entity
    parser.ExternalEntityRefHandler = external
    parser.SkippedEntityHandler = entity
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_ALWAYS)
    try:
        parser.Parse(payload, True)
        return ET.fromstring(payload)
    except Refusal:
        raise
    except (expat.ExpatError, ET.ParseError, ValueError, LookupError):
        raise Refusal('xml_unparseable') from None


def dotted(value, path):
    nodes = [value]
    for segment in path.split('.'):
        if segment == '*':
            require(all(isinstance(n, list) for n in nodes), 'listing_fields')
            nodes = [item for node in nodes for item in node]
        else:
            require(all(isinstance(n, dict) and segment in n for n in nodes), 'listing_fields')
            nodes = [node[segment] for node in nodes]
    return nodes if '*' in path else nodes[0]


def normalize_listing(payload, definition):
    try:
        raw = json.loads(payload, parse_constant=core.panel.reject_constant)
        config = definition['listing']
        items, total = dotted(raw, config['items_path']), dotted(raw, config['total_path'])
        require(isinstance(items, list) and type(total) is int and total >= 0, 'listing_fields')
        rows = []
        for item in items:
            row = {}
            ineligible = {}
            term_fields = {'strength_terms', 'significance_terms'}
            term_paths = [definition['listing_fields'][name]['path'] for name in term_fields]
            # Presence checks include fields that need not be retained in the draw.
            for field in config['required_paths']:
                if not any(path == field or path.startswith(field + '.') for path in term_paths):
                    dotted(item, field)
            for name, field in definition['listing_fields'].items():
                try:
                    value = dotted(item, field['path'])
                except Refusal:
                    if name not in term_fields:
                        raise
                    row[name] = []
                    ineligible[name.removesuffix('_terms')] = 'assessment_terms_missing'
                    continue
                if name == 'item_id':
                    value = str(value)
                    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value), 'listing_fields')
                if field['kind'] == 'list':
                    require(isinstance(value, list) and all(isinstance(v, str) for v in value), 'listing_fields')
                    if field.get('casefold'):
                        value = [v.strip().casefold() for v in value]
                    if name in term_fields and not value:
                        ineligible[name.removesuffix('_terms')] = 'assessment_terms_empty'
                else:
                    require(isinstance(value, (str, int, float, bool)) and value is not None, 'listing_fields')
                row[name] = value
            require(type(row['version']) is int and row['version'] >= 1, 'listing_fields')
            for name in ('published', 'version_date'):
                date.fromisoformat(row[name][:10])
            if ineligible:
                row['ineligibility_reasons'] = ineligible
            rows.append(row)
        return rows, total
    except (ValueError, KeyError, TypeError, IndexError):
        raise Refusal('listing_fields') from None


def listing(definition, window, page, recorder):
    config = definition['listing']
    window = window or {'start': '', 'end': ''}
    url = config['template'].format(page=page, per_page=config['per_page'], start=window['start'], end=window['end'])
    payload, response = recorder.get(url)
    rows, total = normalize_listing(payload, definition)
    for row in rows:
        if definition['listing']['date_selected']:
            require(window['start'] <= row['published'][:10] <= window['end'], 'listing_incomplete')
        row['response_sha256'] = response['sha256']
    return rows, total


def item(definition, item_id, version, recorder):
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', item_id) and type(version) is int and version >= 1, 'invalid_item')
    return recorder.get(definition['article_template'].format(item_id=item_id, item_version=version))


def grades(assessment, definition):
    result = {}
    for dimension, group_type in definition['grade_keyword_types'].items():
        terms = [text(kwd).casefold() for group in assessment.iter()
                 if local(group.tag) == 'kwd-group' and group.get('kwd-group-type') == group_type
                 for kwd in group if local(kwd.tag) == 'kwd']
        scale = definition['scales'][dimension]
        require(bool(terms) and all(t in scale for t in terms), 'unknown_grade_term')
        result[dimension] = {'terms': terms, 'level': min(terms, key=scale.index)}
    return result


def attribute(element, configured):
    # Expanded namespace attributes are configured literally, not guessed by prefix.
    return element.get(configured)


def licence_of(node, definition):
    config = definition['licence']
    values = [attribute(e, config['attribute']) for e in path_elements(node, config['path'])]
    require(len(values) == 1 and isinstance(values[0], str) and values[0], 'licence_not_allowed')
    return values[0]


def selected_date(root, config, *, child_fallback=False):
    dates = [e for e in path_elements(root, config['path']) if e.get(config['attribute']) == config['value']]
    require(len(dates) == 1, 'unexpected_structure')
    value = dates[0].get(config['date_attribute'])
    source = config['date_attribute']
    try:
        if value is None and child_fallback:
            parts = [children(dates[0], name) for name in ('year', 'month', 'day')]
            require(all(len(nodes) == 1 for nodes in parts), 'unexpected_structure')
            value = date(*(int(text(nodes[0])) for nodes in parts)).isoformat()
            source = 'year_month_day'
        require(value is not None, 'unexpected_structure')
        return date.fromisoformat(value).isoformat(), source
    except (ValueError, TypeError, OverflowError):
        raise Refusal('unexpected_structure') from None


def public_date(root, definition):
    return selected_date(root, definition['publication_history'])[0]


def decision_date(root, definition):
    # The article's original reviewed publication, not its preprint posting.
    return selected_date(root, definition['decision_date'], child_fallback=True)


def selected_parts(root, definition):
    allowed = definition['manuscript_parts']
    parts = []
    if 'title' in allowed:
        parts += [('title', e) for e in path_elements(root, ['front', 'article-meta', 'title-group', 'article-title'])]
    if 'abstract' in allowed:
        parts += [('abstract', e) for e in path_elements(root, ['front', 'article-meta', 'abstract']) if e.get('abstract-type') is None]
    if 'body' in allowed:
        parts += [('body', e) for e in children(root, 'body')]
    for back in children(root, 'back'):
        for element in back:
            name = local(element.tag)
            if name in ('app-group', 'ref-list') and name in allowed or (
                name == 'sec' and name in allowed and element.get('sec-type') in definition['back_sec_types']):
                parts.append((name, element))
    return parts


def paragraphs(element, *, with_origins=False):
    """Pinned leaf-block/container rule; returns paragraphs without adding text."""
    def has_block(node):
        return local(node.tag) not in DROPS and any(
            local(c.tag) in BLOCKS or has_block(c) for c in node if local(c.tag) not in DROPS)

    def raw(node):
        if local(node.tag) in DROPS:
            return ''
        pieces = [node.text or '']
        for child in node:
            if local(child.tag) in ('td', 'th'):
                pieces.append(' ')
            pieces.extend((raw(child), child.tail or ''))
        return ''.join(pieces)

    def contains_refs(node):
        return local(node.tag) not in DROPS and (local(node.tag) == 'ref-list' or any(contains_refs(c) for c in node))

    def emit(value, reference):
        value = ' '.join(value.split())
        return [(value, reference)] if value else []

    def visit(node, reference=False):
        reference = reference or local(node.tag) == 'ref-list'
        if local(node.tag) in DROPS:
            return []
        if local(node.tag) in BLOCKS and not has_block(node):
            return emit(raw(node), reference or contains_refs(node))
        result, run = [], [node.text or '']
        run_reference = reference
        for child in node:
            if local(child.tag) in ('td', 'th'):
                run.append(' ')
            if local(child.tag) in DROPS:
                pass
            elif local(child.tag) in BLOCKS or has_block(child):
                result += emit(''.join(run), run_reference)
                run = []
                run_reference = reference
                result += visit(child, reference)
            else:
                run.append(raw(child))
                run_reference = run_reference or contains_refs(child)
            run.append(child.tail or '')
        return result + emit(''.join(run), run_reference)

    result = visit(element)
    return result if with_origins else [value for value, _ in result]


def dropped_characters(node):
    if local(node.tag) in DROPS:
        return nonspace(''.join(node.itertext()))
    return sum(dropped_characters(c) for c in node)


def omitted_parts(root, parts):
    selected = {e for _, e in parts}
    result = {}

    def add(name, chars):
        record = result.setdefault(name, {'elements': 0, 'characters': 0})
        record['elements'] += 1
        record['characters'] += chars

    def visit(node):
        if node in selected:
            return
        # Direct characters are assigned to their element once; child tails belong
        # to the parent, including a selected child's tail.
        add(local(node.tag), nonspace(node.text or '') + sum(nonspace(c.tail or '') for c in node))
        for child in node:
            visit(child)

    for node in root:
        if local(node.tag) in ('front', 'back', 'floats-group'):
            visit(node)
    return result


def build(definition, payload, plan):
    root = parse_xml(payload, definition)
    require(local(root.tag) == definition['root'] and all(local(e.tag) in ROOT_CHILDREN for e in root), 'unexpected_structure')
    require(root.get('article-type') in definition['article_types'], 'article_type_not_allowed')
    require(all(len(children(root, n)) == 1 for n in ('front', 'body', 'back')), 'unexpected_structure')
    roles = definition['sub_article_roles']
    mapped, unknown = [], {}
    for element in children(root, 'sub-article'):
        kind = element.get('article-type', '')
        role = roles.get(kind)
        if role:
            mapped.append((role, element))
        else:
            unknown[kind] = unknown.get(kind, 0) + 1
    assessments = [e for role, e in mapped if role == 'assessment']
    require(bool(assessments), 'no_assessment')
    require(len(assessments) == 1, 'unexpected_structure')
    require(any(role == 'review' for role, e in mapped), 'no_reviews')
    grade = grades(assessments[0], definition)
    licence = licence_of(root, definition)
    require(licence in plan['licence_allow'], 'licence_not_allowed')
    own_licences = 0
    for element in children(root, 'sub-article'):
        permissions = [e for e in element.iter() if local(e.tag) == 'permissions']
        if permissions:
            values = [attribute(e, definition['licence']['attribute']) for p in permissions for e in p.iter() if local(e.tag) == 'license']
            require(bool(values) and all(v in plan['licence_allow'] for v in values), 'licence_not_allowed')
            own_licences += len(values)
    parts = selected_parts(root, definition)
    require(not any(local(e.tag) in ('sub-article', 'response') for _, part in parts for e in part.iter()), 'unexpected_structure')
    emitted, marker = [], []
    for name, part in parts:
        ps = paragraphs(part, with_origins=True)
        emitted += [value for value, _ in ps]
        marker += [value for value, reference in ps if not reference]
    manuscript = '\n\n'.join(emitted)
    original = sum(nonspace(''.join(e.itertext())) for _, e in parts)
    dropped = sum(dropped_characters(e) for _, e in parts)
    accounting = {'selected_nonwhitespace': original, 'manuscript_nonwhitespace': nonspace(manuscript), 'dropped_nonwhitespace': dropped}
    require(original == nonspace(manuscript) + dropped, 'unexpected_structure')
    documents = []
    for index, (role, node) in enumerate(mapped):
        bodies = children(node, 'body')
        require(len(bodies) == 1 and not any(local(e.tag) in ('sub-article', 'response') for e in bodies[0].iter()), 'unexpected_structure')
        value = '\n'.join(paragraphs(bodies[0]))
        require(bool(value), 'no_assessment' if role == 'assessment' else 'no_reviews')
        documents.append({'id': f'{role}_{index:03d}', 'role': role, 'text': value})
    try:
        since = public_date(root, definition)
    except (ValueError, KeyError):
        raise Refusal('unexpected_structure') from None
    reviewed_on, date_source = decision_date(root, definition)
    facts = {'accounting': accounting, 'unknown_sub_articles': unknown, 'decision_date_source': date_source,
             'sub_articles_by_role': {role: sum(r == role for r, _ in mapped) for role in set(roles.values())},
             'own_licences_checked': own_licences, 'unselected': omitted_parts(root, parts),
             'selected_parts': {name: sum(n == name for n, _ in parts) for name in set(definition['manuscript_parts'])},
             'typed_abstracts_omitted': sum(e.get('abstract-type') is not None for e in path_elements(root, ['front', 'article-meta', 'abstract'])),
             'root_responses_omitted': len(children(root, 'response'))}
    return {'manuscript': manuscript, 'marker_text': '\n\n'.join(marker), 'documents': documents,
            'leak_references': [], 'grades': grade, 'licence': licence, 'facts': facts,
            'manuscript_public_since': since, 'decision_date': reviewed_on,
            'parser': {'name': 'xml.etree.ElementTree', 'version': sys.version.split()[0], 'entity_guard': expat.EXPAT_VERSION}}


def probe(definition, item_id, version, recorder, *, listing_page=1):
    results = {name: 'not_checked' for name in PROBE_FACTS}
    payload = None
    try:
        payload, _ = item(definition, item_id, version, recorder)
        results['file_served'] = 'ok'
    except Refusal as exc:
        if str(exc) in ('source_refused', 'source_unreachable'):
            raise
        results['file_served'] = str(exc)
    # A single JSON page, selected by the configured item-specific probe template.
    try:
        url = definition['listing']['probe_template'].format(item_id=item_id, page=listing_page)
        page, _ = recorder.get(url)
        rows, total = normalize_listing(page, definition)
        require(total >= 1 and len(rows) == 1 and rows[0]['item_id'] == item_id and rows[0]['version'] >= version
                and not rows[0].get('ineligibility_reasons'), 'listing_fields')
        results['listing_fields'] = 'ok'
    except Refusal as exc:
        if str(exc) in ('source_refused', 'source_unreachable'):
            raise
        results['listing_fields'] = str(exc)
    if payload is None:
        return results
    try:
        root = parse_xml(payload, definition)
        results['xml_parse'] = 'ok'
    except Refusal as exc:
        results['xml_parse'] = str(exc)
        return results
    results['root'] = 'ok' if local(root.tag) == definition['root'] else 'root_mismatch'
    results['children'] = 'ok' if (all(local(e.tag) in ROOT_CHILDREN for e in root) and
        all(len(children(root, n)) == 1 for n in ('front', 'body', 'back'))) else 'children_mismatch'
    results['article_type'] = 'ok' if root.get('article-type') in definition['article_types'] else 'article_type_not_allowed'
    roles = definition['sub_article_roles']
    assessments = [e for e in children(root, 'sub-article') if roles.get(e.get('article-type')) == 'assessment']
    results['assessment'] = 'ok' if len(assessments) == 1 else 'assessment_count'
    reviews = [e for e in children(root, 'sub-article') if roles.get(e.get('article-type')) == 'review']
    results['reviews'] = 'ok' if reviews else 'no_reviews'
    if len(assessments) == 1:
        try:
            decision_date(root, definition)
            results['decision_date'] = 'ok'
        except Refusal as exc:
            results['decision_date'] = str(exc)
        try:
            grades(assessments[0], definition)
            results['grade_groups'] = 'ok'
        except Refusal as exc:
            results['grade_groups'] = str(exc)
        assessment_text = ' '.join(' '.join(paragraphs(b)) for b in children(assessments[0], 'body'))
        selected = ' '.join(' '.join(paragraphs(e)) for e in root if local(e.tag) in ('front', 'body', 'back'))
        results['assessment_separate'] = 'ok' if assessment_text and assessment_text not in selected else 'assessment_overlap'
    try:
        licence_of(root, definition)
        results['licence'] = 'ok'
    except Refusal:
        results['licence'] = 'licence_missing'
    try:
        public_date(root, definition)
        results['publication_history'] = 'ok'
    except (Refusal, ValueError, KeyError):
        results['publication_history'] = 'publication_history_missing'
    return results
