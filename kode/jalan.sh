#!/bin/bash
# Menjalankan program (paling banyak dua bersamaan) dan menyimpan keluarannya.  bash jalan.sh k04_a k04_b
cd "$(dirname "$0")" || exit 1; export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
satu(){ s=$SECONDS; ../../build/.venv-streamlit/bin/python "$1.py" > "hasil_$1.txt" 2> "/tmp/galat_$1.txt" || tail -5 "/tmp/galat_$1.txt"; echo "== $1 $((SECONDS-s)) dtk"; }
export -f satu; printf '%s\n' "$@" | xargs -n1 -P2 bash -c 'satu "$0"'; for n in "$@"; do echo "--- $n"; cat "hasil_$n.txt"; done
