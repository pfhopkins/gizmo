"""makefile_sources.py follows the Makefile's conditional source lists and refuses what it cannot follow."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from makefile_sources import sources  # noqa: E402

MAKEFILE = """\
CORE_OBJS = a.o b.o
UNUSED_OBJS = never.o
GPU_OBJS = g.o
OBJS = $(CORE_OBJS) \\
       $(LATE_OBJS)
ifeq (FOO,$(findstring FOO,$(CONFIGVARS)))
OBJS += foo.o
else
OBJS += nofoo.o  # a comment
endif
ifneq (BAR,$(findstring BAR,$(CONFIGVARS)))
GPU_OBJS += nobar.o
endif
ifeq (SOLVER 1,$(findstring SOLVER 1,$(CONFIGVARS)))
OBJS += solver1.o
endif
LATE_OBJS = old.o
LATE_OBJS = late.o
"""


def test_conditions_and_link_order(tmp_path):
    (tmp_path / "Makefile").write_text(MAKEFILE)
    mk = str(tmp_path / "Makefile")
    assert sources(mk, "#define BAR \n") == ["a.cc", "b.cc", "late.cc", "nofoo.cc", "g.cc"]
    assert sources(mk, "#define FOO \n") == ["a.cc", "b.cc", "late.cc", "foo.cc", "g.cc", "nobar.cc"]
    assert sources(mk, "#define FOOBAR \n") == ["a.cc", "b.cc", "late.cc", "foo.cc", "g.cc"]  # findstring: substrings match
    assert "solver1.cc" in sources(mk, "#define SOLVER 1\n")  # an option with a space, as NUCLEAR_NETWORK_SOLVER 1
    assert "solver1.cc" not in sources(mk, "#define SOLVER 2\n")


@pytest.mark.parametrize("text", ["ifdef SOMETHING\nOBJS += c.o\nendif\n",
                                  "ifeq ($(SYSTYPE),\"X\")\nOBJS += c.o\nendif\n",
                                  "ifeq (A,$(findstring A,$(CONFIGVARS)))\nelse ifeq (B,$(findstring B,$(CONFIGVARS)))\nOBJS += b.o\nendif\n",
                                  "OBJS := c.o\n", "OBJS ?= c.o\n", "override OBJS += c.o\n", "export OBJS += c.o\n",
                                  "OBJS += $(patsubst %.cc,%.o,$(wildcard dir/*.cc))\n"])
def test_what_it_cannot_follow_is_an_error(tmp_path, text):
    (tmp_path / "Makefile").write_text(text)
    with pytest.raises(SystemExit):
        sources(str(tmp_path / "Makefile"), "")
