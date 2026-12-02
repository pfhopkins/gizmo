#!/usr/bin/env python3
"""Print the source files the Makefile compiles for a Config, in its link order, so CMake uses the Makefile's own lists.

usage: makefile_sources.py MAKEFILE GIZMO_config.h
Reads every `*OBJS = / +=` assignment (`=` resets a list, `+=` appends, as in make) and evaluates the
`ifeq/ifneq (OPT,$(findstring OPT,$(CONFIGVARS)))` blocks around them against the text of GIZMO_config.h
(plus OPENMP, as the Makefile does); the result is $(OBJS) then $(GPU_OBJS), the Makefile's link line, with
other lists expanded where they are named. An object list assigned in any other way (:=, ?=, override, export)
or inside any other kind of condition (ifdef, else-if chains, machine blocks) is an error, so a Makefile change
this script cannot follow is not missed silently.
"""
import os
import re
import sys

FINDSTRING = re.compile(r'^(ifeq|ifneq)\s*\(\s*([^,]+?)\s*,\s*\$\(findstring\s+([^,]+?)\s*,\s*\$\(CONFIGVARS\)\s*\)\s*\)$')
ASSIGN = re.compile(r'^(?:(override|export)\s+)?(\w*OBJS)\s*([:?+]?=)\s*(.*)$')


def logical_lines(path):
    text = open(path, errors='replace').read().replace('\\\n', ' ')
    for line in text.split('\n'):
        yield line.split('#')[0].strip()


def sources(makefile, configvars):
    configvars += ' OPENMP'
    stack = []  # [active, understood]
    lists = {}
    for s in logical_lines(makefile):
        m = FINDSTRING.match(s)
        if m:
            kind, a, b = m.groups()
            hit = (a == b and b in configvars)
            stack.append([hit if kind == 'ifeq' else not hit, True])
        elif re.match(r'^(ifeq|ifneq|ifdef|ifndef)\b', s):
            stack.append([True, False])
        elif s == 'else':
            stack[-1][0] = not stack[-1][0]
        elif s.startswith('else'):
            stack[-1][1] = False  # else-if chain: not evaluated
        elif s == 'endif':
            stack.pop()
        else:
            m = ASSIGN.match(s)
            if not m:
                continue
            prefix, name, op, value = m.groups()
            if any(not k for _, k in stack):
                sys.exit('%s: %s assigned inside a condition this script cannot evaluate: %s' % (makefile, name, s[:80]))
            if prefix or op in (':=', '?='):
                sys.exit('%s: %s assigned with a form this script does not follow: %s' % (makefile, name, s[:80]))
            words = value.split()
            if any('$(' in w and not re.fullmatch(r'\$\(\w*OBJS\)', w) for w in words):
                sys.exit('%s: cannot expand %s' % (makefile, s[:80]))
            if all(a for a, _ in stack):
                lists[name] = (lists.get(name, []) if op == '+=' else []) + words

    def expand(name, seen=()):
        if name in seen:
            sys.exit('%s: %s refers to itself' % (makefile, name))
        out = []
        for w in lists.get(name, []):
            out += expand(w[2:-1], seen + (name,)) if w.startswith('$(') else [w]
        return out
    objs = [w[:-2] + '.cc' for w in expand('OBJS') + expand('GPU_OBJS') if w.endswith('.o')]
    return [f for f in dict.fromkeys(objs) if f != 'compile_time_info.cc']


if __name__ == '__main__':
    makefile, header = sys.argv[1:3]
    src = os.path.dirname(os.path.abspath(makefile))
    out = sources(makefile, open(header).read())
    missing = [f for f in out if not os.path.exists(os.path.join(src, f))]
    if missing:
        sys.exit('listed in the Makefile but not found: ' + ' '.join(missing))
    print('\n'.join(out))
