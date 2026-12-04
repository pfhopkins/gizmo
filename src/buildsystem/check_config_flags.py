#!/usr/bin/env python3
"""Stop the build if an active Config.sh option is read by no source file.

usage: check_config_flags.py SRC_DIR CONFIG_FILE

An option is "known" if its name appears, outside comments, in a source or
header file under SRC_DIR or in a Makefile there (Makefiles test options
through $(CONFIGVARS)). Template_Config.sh and the generated GIZMO_config.h /
compile_time_info.cc do not count. A misspelled or removed option is therefore
reported instead of being silently ignored. Exit status 1 if any is unknown.
"""
import os
import re
import sys

SOURCE_SUFFIXES = ('.c', '.cc', '.cpp', '.cxx', '.C', '.cu', '.h', '.hpp', '.hh', '.hxx', '.H', '.cuh',
                   '.tpp', '.ipp', '.inc', '.F', '.F90', '.f90', '.perl', '.pl')
SKIP_FILES = ('GIZMO_config.h', 'compile_time_info.cc', 'Template_Config.sh')
IDENT = re.compile(r'[A-Za-z_][A-Za-z_0-9]*')
C_COMMENT = re.compile(r'/\*.*?\*/|//[^\n]*', re.S)


def is_makefile(name):
    return name.startswith('Makefile') or name.startswith('config-makefile')


def source_words(src_dir):
    """All identifiers outside comments in the compiled-in sources and Makefiles."""
    words = set()
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for name in files:
            if name in SKIP_FILES:
                continue
            make = is_makefile(name)
            if not make and not name.endswith(SOURCE_SUFFIXES):
                continue
            with open(os.path.join(root, name), errors='replace') as f:
                text = f.read()
            if make or name.endswith(('.perl', '.pl')):
                text = re.sub(r'#[^\n]*', '', text)
            else:
                text = C_COMMENT.sub('', text)
            words.update(IDENT.findall(text))
    return words


def active_options(config):
    """Names of the active options in a Config.sh, read as prepare-config.perl reads them: the first
    whitespace-separated field of a line, skipped if it starts with '#', its name the part before '='.
    A name that is not a valid identifier is returned whole, so it is reported."""
    opts = []
    with open(config, errors='replace') as f:
        for line in f:
            fields = line.split()
            if not fields or fields[0].startswith('#'):
                continue
            name = fields[0].split('=')[0]
            opts.append(name if IDENT.fullmatch(name) else fields[0])
    return opts


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src_dir, config = sys.argv[1:]
    known = source_words(src_dir)
    unknown = [o for o in active_options(config) if o not in known]
    if not unknown:
        return 0
    err = sys.stderr
    print('\nThe following options are active in %s, but are not used in any of the' % config, file=err)
    print('source files or Makefiles. Check for typos or removed options and deactivate them:\n', file=err)
    for o in dict.fromkeys(unknown):
        print('error: unknown Config.sh option ' + o, file=err)
    print("\nIn case you want to suppress this check, build with 'make build' instead of 'make'.\n", file=err)
    return 1


if __name__ == '__main__':
    sys.exit(main())
