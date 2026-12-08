set datafile separator ","
set grid lw 0.5 lc rgb "#dddddd"
set key top right box opaque
set terminal pngcairo size 1100,480 enhanced font "Segoe UI,10"

set output "D:/Semester 5/results/sps_enose/results/gnuplot/signal.png"
set title "explosives | expl_000 | ch=MOX1 | filter=gaussian - Domain Waktu (Raw vs Processed)"
set xlabel "Waktu / Tegangan [s atau V]"
set ylabel "Respons Sensor"
plot "D:/Semester 5/results/sps_enose/results/explosives_signal.csv" every ::1 using 1:2 with lines lw 1.2 lc rgb "#888888" title "Raw", \
     "D:/Semester 5/results/sps_enose/results/explosives_signal.csv" every ::1 using 1:3 with lines lw 2.0 lc rgb "#1f77b4" title "Processed"

set output "D:/Semester 5/results/sps_enose/results/gnuplot/spectrum.png"
set title "explosives | expl_000 | ch=MOX1 | filter=gaussian - Spektrum Frekuensi (PSD)"
set xlabel "Frekuensi [Hz]"
set ylabel "PSD (log)"
set logscale y
plot "D:/Semester 5/results/sps_enose/results/explosives_spectrum.csv" every ::1 using 1:($2 > 1e-18 ? $2 : 1e-18) with lines lw 2.0 lc rgb "#d62728" title "PSD"
unset logscale y
