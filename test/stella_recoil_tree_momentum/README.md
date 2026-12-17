# stella_recoil_tree_momentum

Between two tree builds a node learns of a velocity change only through the pending momentum (`P.dp`) of its members. The
feedback walk books the kick of every gas cell there. This test checks that the recoil of the star is booked as well.

A star recoils only if all the gas in its kernel lies on one ray. In every other case the kicks on the gas sum to zero and there
is nothing to book. The case is rare and the effect is a wrong velocity of the nodes that hold the star, until their moments are
next derived from the particles.

## Setup

Configuration of `radp_starside` plus `INPUT_READ_STELLA_STARS`. A uniform box of 12^3 gas cells at rest and one 40 Msun star,
1 Myr old. One rank. A driver does a tree build, one feedback pass, the tree update with the pending kicks and a second build,
once with the star's regular kernel and once with a kernel that holds only the nearest gas cell. No particle moves in between, so
the second build gives the momentum every node should have.

## What is tested

- With one gas cell in the kernel, every updated node has the momentum of the fresh build (1e-6 of the recoil).
- With the regular kernel the same holds (1e-6 of the momentum given); this is true with or without the star's share.
- The two cases have one receiver with a full recoil, and at least 20 receivers without one.
- Star and gas together conserve momentum.
- The feedback pass asked for no refresh of the node moments, which would hide the error in a run.

Without the star's share the first check fails: the nodes keep the momentum of the gas cell alone.

## What is not tested

The other feedback velocity changes that are not booked for the tree: the velocity supernova ejecta bring, the radiation pressure
computed per gas cell, and the part of a wind kick that comes from the added mass. Forces are not measured.
