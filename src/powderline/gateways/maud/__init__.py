"""MAUD gateway for PowderLine (imports **zero** GSAS-II).

The ``maud.rietveld`` path drives MAUD (Materials Analysis Using Diffraction,
https://github.com/luttero/Maud), a Java program run as a subprocess, from the
optional ``maud`` pixi environment. Importing this package starts no Java and
imports no engine: the schema layer (:mod:`.schema`, :mod:`.scattering`) and the
identity reader (:mod:`.identity`) run anywhere; ``powderline <recipe.json>``
serves these recipes (the one CLI, P-06).

Code comments and docstrings here cite the private MAUD plan's ids (``MPD-nn``
decisions, ``MQ-nn`` register rows): they explain *why* and never reach a user.
"""
