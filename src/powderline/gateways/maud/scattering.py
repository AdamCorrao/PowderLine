"""MAUD's X-ray scatterers (engine-free; generated, do not edit).

Written by ``scripts/generate_maud_scattering_table.py`` from MAUD 3.09's ``files/atominfo.cif`` in ``Files.jar``
(sha256 ``78e951bd6269e9d449d2d831d6be892a2a8ab10d86213fd3c7c126b06ab7c46e``):
the labels of its 4-term Cromer-Mann loop, where MAUD looks an atom's X-ray form factor up by its exact symbol
(MPD-63, MPD-66). 104 element symbols and 112 ions in the CIF spelling, which is also MAUD's (``Ca2+``);
the loop's other labels (``Cval``, ``Siv``, ``Sival``) are not offered. Only symbols are recorded here, no MAUD
data. The set moves with the pinned MAUD version (a deliberate change).
"""
from __future__ import annotations

#: Bare element symbols MAUD has an X-ray form factor for.
MAUD_ELEMENTS = frozenset("""
Ac Ag Al Am Ar As At Au B Ba Be Bi Bk Br C Ca Cd Ce Cf Cl Cm Co Cr Cs Cu D Dy Er Es Eu F Fe Fm Fr Ga Gd Ge H
He Hf Hg Ho I In Ir K Kr La Li Lr Lu Md Mg Mn Mo N Na Nb Nd Ne Ni No Np O Os P Pa Pb Pd Pm Po Pr Pt Pu Ra Rb
Re Rh Rn Ru S Sb Sc Se Si Sm Sn Sr Ta Tb Tc Te Th Ti Tl Tm U V W Xe Y Yb Zn Zr
""".split())

#: Ions MAUD has an X-ray form factor for, in the recipe (CIF) spelling, which MAUD reads as written.
MAUD_IONS = frozenset("""
Ac3+ Ag1+ Ag2+ Al3+ Au1+ Au3+ Ba2+ Be2+ Bi3+ Bi5+ Br1- Ca2+ Cd2+ Ce3+ Ce4+ Cl1- Co2+ Co3+ Cr2+ Cr3+ Cs1+ Cu1+
Cu2+ Dy3+ Er3+ Eu2+ Eu3+ F1- Fe2+ Fe3+ Ga3+ Gd3+ Ge4+ H1- Hf4+ Hg1+ Hg2+ Ho3+ I1- In3+ Ir3+ Ir4+ K1+ La3+
Li1+ Lu3+ Mg2+ Mn2+ Mn3+ Mn4+ Mo3+ Mo5+ Mo6+ Na1+ Nb3+ Nb5+ Nd3+ Ni2+ Ni3+ Np3+ Np4+ Np6+ O1- O2- Os4+ Pb2+
Pb4+ Pd2+ Pd4+ Pm3+ Pr3+ Pr4+ Pt2+ Pt4+ Pu3+ Pu4+ Pu6+ Ra2+ Rb1+ Rh3+ Rh4+ Ru3+ Ru4+ Sb3+ Sb5+ Sc3+ Si4+ Sm3+
Sn2+ Sn4+ Sr2+ Ta5+ Tb3+ Th4+ Ti2+ Ti3+ Ti4+ Tl1+ Tl3+ Tm3+ U3+ U4+ U6+ V2+ V3+ V5+ W6+ Y3+ Yb2+ Yb3+ Zn2+
Zr4+
""".split())

ENGINE_LABEL = "MAUD 3.09"
