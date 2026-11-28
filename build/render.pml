load tetranuc_601_NRL197_initial.pdb, m
hide everything
bg_color white
set cartoon_ring_mode, 3
set cartoon_ladder_mode, 1
set ray_opaque_background, 1
show cartoon
color grey70, chain I+J
color tv_blue, chain A+B+C+D+E+F+G+H
color tv_orange, chain K+L+M+N+O+P+Q+R
color forest, chain S+T+U+V+W+X+Y+Z
color firebrick, chain a+b+c+d+e+f+g+h
orient
zoom m, 10
png tetranuc_601_NRL197_initial.png, width=1800, height=1400, dpi=200, ray=1
