#!/usr/bin/env python3
"""Warn where Template_Config.sh and the source disagree (never fails the build).

usage: check_template.py SRC_DIR [--list]

1. Template options that no source file or Makefile reads.
2. Uppercase names tested in an #if/#ifdef/#elif line that are neither listed in
   Template_Config.sh nor #defined in the source (so they can only be set from outside).
Without --list only the counts are printed.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_config_flags import C_COMMENT, SKIP_FILES, source_words  # noqa: E402

COND = re.compile(r'^\s*#\s*(?:el)?if(?:n?def)?\b(.*)')
DEFINE = re.compile(r'^\s*#\s*define\s+([A-Za-z_0-9]+)')
NAME = re.compile(r'\b[A-Z][A-Z0-9_]{3,}\b')
C_SOURCES = ('.c', '.cc', '.cpp', '.cu', '.h', '.hpp', '.hh')  # where #if lines are read
OUTSIDE = ('KOKKOS', 'MPI', 'OMPI', 'H5', 'HDF5', 'SUNDIALS', 'CVODE', 'OPENMP', 'GIZMO_CONFIG', '__')


def template_options(src_dir):
    opts = set()
    with open(os.path.join(src_dir, 'Template_Config.sh'), errors='replace') as f:
        for line in f:
            m = re.match(r'\s*#{0,3}\s*([A-Z][A-Z0-9_]{2,})\b(=|\s|$)', line)
            if m:
                opts.add(m.group(1))
    return opts


def tested_in_conditionals(src_dir):
    tested, defined = {}, set()
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for name in files:
            if name in SKIP_FILES or not name.endswith(C_SOURCES):
                continue
            with open(os.path.join(root, name), errors='replace') as f:
                text = C_COMMENT.sub(' ', f.read()).replace('\\\n', ' ')
            for line in text.split('\n'):
                m = COND.match(line)
                if m:
                    for x in NAME.findall(m.group(1)):
                        tested.setdefault(x, os.path.relpath(os.path.join(root, name), src_dir))
                m = DEFINE.match(line)
                if m:
                    defined.add(m.group(1))
    return tested, defined


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src_dir = sys.argv[1]
    tmpl = template_options(src_dir)
    read = source_words(src_dir)
    tested, defined = tested_in_conditionals(src_dir)
    unread = sorted(o for o in tmpl if o not in read)
    unlisted = sorted(x for x in tested if x not in tmpl and x not in defined and not x.startswith(OUTSIDE))
    if '--list' in sys.argv:
        print('Template_Config.sh options read by no source file or Makefile:')
        print(''.join('   %s\n' % o for o in unread))
        print('Names tested in the source but missing from Template_Config.sh (first use):')
        print(''.join('   %s  (%s)\n' % (x, tested[x]) for x in unlisted))
    elif unread or unlisted:
        print("warning: %d Template_Config.sh options are read nowhere, %d names tested in the source are not in it;"
              " 'make check_template' lists them" % (len(unread), len(unlisted)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
