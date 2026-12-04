# n12_l20_tw34.3_k5flip

Copy of `n12_l20_tw34.3` with the sequence of nucleosome 5's DNA window (strand-I bp 815-1001 = 20 bp + 147 bp + 20 bp,
the range `pull_mono.py --k 5 --nrl 167 --flank 20` cuts) replaced by its reverse complement. DNA path and histones are unchanged
(backbone identical, bases refitted as in `make_601_dna.py`). In the nucleosome frame this turns the sequence about the dyad:
the bp that sat at dyad + x sits at dyad - x. Only for mononucleosome runs with `--k 5 --nrl 167 --flank 20`; the rest of the
array is the source array and is not meant to be used from here.

Made with `explicit_ion/model/flip_window_seq.py n12_l20_tw34.3 n12_l20_tw34.3_k5flip --k 5 --nrl 167 --flank 20`
(242 of 374 bases replaced). `fasta.txt` holds the old and the new window, strand I 5'->3'.

Purpose (guide lane, #15, user 2026-12-04): sequence direction test. Does the side that opens first follow the 601 direction?
Compared with the same mono run on the source array (mono_s1 and more seeds).
