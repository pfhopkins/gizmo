#!/usr/bin/env python3
"""Write GIZMO_config.h and compile_time_info.cc from a Config.sh (same output as file_io/prepare-config.perl).

usage: prepare_config.py CONFIG OUT_DIR [SRC_DIR]
SRC_DIR (default OUT_DIR) holds declarations/precompiler_logic.h and Template_Config.sh.
"""
import os
import re
import sys

PERL_SPACE = re.compile(r'[ \t\n\r\f\v]+')  # Perl's \s on bytes

TAIL = r'''const char *compile_time_config_literal(void) {return
%s"";}
/* the effective options, one per line, NAME or NAME=value, sorted by name */
const char *compile_time_effective_options(void)
{
    static char *text = NULL;
    if(text) {return text;}
    size_t length = 1;
    for(int k = 0; effective_option_table[k][0]; k++) {length += strlen(effective_option_table[k][0]) + strlen(effective_option_table[k][1]) + 2;}
    text = (char *) malloc(length); text[0] = 0;
    for(int k = 0; effective_option_table[k][0]; k++)
    {
        strcat(text, effective_option_table[k][0]);
        if(effective_option_table[k][1][0]) {strcat(text, "="); strcat(text, effective_option_table[k][1]);}
        strcat(text, "\n");
    }
    return text;
}
/* 64-bit FNV-1a hash of the effective options: equal for builds with the same effective settings */
unsigned long long compile_time_effective_options_fnv1a64(void)
{
    unsigned long long hash = 14695981039346656037ULL;
    for(const unsigned char *c = (const unsigned char *) compile_time_effective_options(); *c; c++) {hash ^= *c; hash *= 1099511628211ULL;}
    return hash;
}
const char *compile_time_compiler_version(void)
{
#ifdef __VERSION__
    return __VERSION__;
#else
    return "unknown";
#endif
}
'''


def perl_lines(path):
    """Lines as Perl reads them: bytes kept (latin-1), split at \\n only, each with its terminator."""
    with open(path, encoding='latin-1', newline='') as f:
        text = f.read()
    return [x + '\n' for x in text.split('\n')[:-1]] + ([text.split('\n')[-1]] if not text.endswith('\n') and text else [])


def main():
    config, out_dir = sys.argv[1:3]
    src_dir = sys.argv[3] if len(sys.argv) > 3 else out_dir
    header = ['#ifndef GIZMO_config_H\n#define GIZMO_config_H\n']
    printed = ['#include <stdio.h>\nvoid output_compile_time_options(void)\n{\nprintf(\n']
    names, literal = set(), ''
    for line in perl_lines(config):
        fields = PERL_SPACE.split(line[:-1].strip(' \t\n\r\f\v'))  # line[:-1]: Perl's chop, also on a last line without newline
        if not fields[0] or fields[0].startswith('#'):
            continue
        name, _, value = fields[0].partition('=')
        header.append('#define %s %s\n' % (name, value.split('=')[0]))
        printed.append('"        %s\\n"\n' % fields[0])
        names.add(name)
        literal += '"%s\\n"\n' % re.sub(r'(["\\])', r'\\\1', fields[0])
    header.append('#endif\n')
    printed.append('"\\n");\n}\n')
    for rel, is_header in (('declarations/precompiler_logic.h', True), ('Template_Config.sh', False)):
        path = os.path.join(src_dir, rel)
        if not os.path.exists(path):
            continue
        for line in perl_lines(path):
            m = (re.match(r'\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(\s|$)', line, re.ASCII) if is_header
                 else re.match(r'\s*#*\s*([A-Z][A-Z0-9_]{2,})(\s|=|$)', line, re.ASCII))
            if m:
                names.add(m.group(1))
    printed.append('\n#include <string.h>\n#include <stdlib.h>\n'
                   '#include "GIZMO_config.h"\n#include "declarations/precompiler_logic.h"\n'
                   '#define GIZMO_OPTION_VALUE_STRING(...) #__VA_ARGS__\n'
                   '#define GIZMO_OPTION_VALUE(...) GIZMO_OPTION_VALUE_STRING(__VA_ARGS__)\n'
                   'static const char *effective_option_table[][2] = {\n')
    for name in sorted(names):
        printed.append('#ifdef %s\n    {"%s", GIZMO_OPTION_VALUE(%s)},\n#endif\n' % (name, name, name))
    printed.append('    {NULL, NULL}\n};\n')
    printed.append(TAIL % literal)
    for name, parts in (('GIZMO_config.h', header), ('compile_time_info.cc', printed)):
        with open(os.path.join(out_dir, name), 'w', encoding='latin-1', newline='') as f:
            f.write(''.join(parts))

if __name__ == '__main__':
    main()
